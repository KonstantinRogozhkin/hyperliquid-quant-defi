"""``build_desk_analytics_payload``: the complete ``/api/v1/analytics`` JSON payload.

Extracted verbatim from ``hl_quant.hl_analytics_risk`` (now a re-export facade)."""

from __future__ import annotations

from datetime import datetime, timezone
import math
from pathlib import Path
from typing import Any

import pandas as pd

from hl_quant.common.io import dict_or_empty
from hl_quant.common.parquet import read_parquet_cached as _read_parquet_cached
from hl_quant.common.num import as_float as _f
from hl_quant.domain.share_history import (
    FUND_MGMT_FEE_PCT,
    FUND_PERF_FEE_PCT,
    _to_utc_dt,
    calculate_share_history,
)
from hl_quant.common.portfolio_store import portfolio_store
from hl_quant.domain.strategy_registry import STRATEGY_REGISTRY
from hl_quant.portfolio.compare_equity import tier0_rates
from hl_quant.analytics._shared import (
    MIN_APY_DAYS,
    MIN_SHARPE_DAYS,
    STRATEGY_NAMES,
    _effective_experimental_analytics_ids,
    _read_json,
)
from hl_quant.analytics.performance import (
    _window_return,
    _with_inception_anchor,
    compute_correlation_matrix,
    compute_ols_market_exposure,
    compute_series_performance,
)
from hl_quant.analytics.sources import (
    _load_benchmarks,
    _load_testnet_live_series,
)
from hl_quant.analytics.exposure import (
    build_consolidated_risk_exposure,
)
from hl_quant.analytics.readiness import (
    compute_strategy_readiness_and_capacity,
)
from hl_quant.analytics.sleeve_rows import (
    _compute_row_idle_cash_and_capital_eff,
    _compute_row_neutrality_audit,
    _compute_row_pnl_bridge,
)


def _compute_metrics_by_window(
    row: dict[str, Any],
    curve: dict[str, Any] | None,
    cutoff_ms: int,
    *,
    intraday: tuple[list[str], list[float]] | None = None,
) -> dict[str, Any]:
    net_rets = dict_or_empty(row.get("net_returns"))

    def _parse_series(raw_dates: list[Any], raw_shares: list[Any]) -> tuple[list[datetime], list[float]]:
        dts: list[datetime] = []
        vals: list[float] = []
        for dt_s, sh in zip(raw_dates, raw_shares, strict=False):
            dt = _to_utc_dt(str(dt_s))
            val = _f(sh, float("nan"))
            if dt is not None and math.isfinite(val) and val > 0.0:
                dts.append(dt)
                vals.append(val)
        return dts, vals

    intra_dts: list[datetime] = []
    intra_vals: list[float] = []
    if intraday is not None:
        intra_dts, intra_vals = _parse_series(intraday[0], intraday[1])

    curve_dts: list[datetime] = []
    curve_vals: list[float] = []
    if isinstance(curve, dict):
        c_dates = curve.get("dates") or []
        c_shares = curve.get("net_shares") or curve.get("gross_shares") or []
        if c_dates and len(c_dates) == len(c_shares):
            curve_dts, curve_vals = _parse_series(c_dates, c_shares)

    # 24h return: compute from intraday observations first, falling back to daily curve closes
    ret_24h: float | None = net_rets.get("24h", net_rets.get("1d"))
    if ret_24h is None:
        if len(intra_dts) >= 2:
            r24, _ = _window_return(intra_dts, intra_vals, days_back=1)
            if r24 is not None:
                ret_24h = round(r24, 4)
        if ret_24h is None and len(curve_dts) >= 2:
            r24_c, _ = _window_return(curve_dts, curve_vals, days_back=1)
            if r24_c is not None:
                ret_24h = round(r24_c, 4)

    # since_deploy return: prefer exact intraday timestamp cutoff when available, else daily curve
    since_deploy_ret: float | None = net_rets.get("all_time")
    if cutoff_ms > 0:
        since_deploy_ret = None
        if intra_dts:
            pts = [(int(dt.timestamp() * 1000.0), v) for dt, v in zip(intra_dts, intra_vals, strict=False)]
            before_or_at = [v for ts, v in pts if ts <= cutoff_ms]
            after_or_at = [v for ts, v in pts if ts >= cutoff_ms]
            if before_or_at and after_or_at:
                anchor = before_or_at[-1]
                since_deploy_ret = round(((after_or_at[-1] / anchor) - 1.0) * 100.0, 4) if anchor > 0.0 else None
            elif len(after_or_at) >= 2 and after_or_at[0] > 0.0:
                since_deploy_ret = round(((after_or_at[-1] / after_or_at[0]) - 1.0) * 100.0, 4)
            elif len(after_or_at) == 1:
                since_deploy_ret = 0.0
        elif isinstance(curve, dict):
            dates = curve.get("dates") or []
            shares = curve.get("net_shares") or curve.get("gross_shares") or []
            if dates and len(dates) == len(shares):
                cutoff_day = datetime.fromtimestamp(cutoff_ms / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d")
                sliced = [
                    float(sh)
                    for dt, sh in zip(dates, shares, strict=False)
                    if str(dt)[:10] >= cutoff_day and sh is not None and math.isfinite(_f(sh, float("nan")))
                ]
                if len(sliced) >= 2 and sliced[0] > 0.0:
                    since_deploy_ret = round(((sliced[-1] / sliced[0]) - 1.0) * 100.0, 4)
                elif len(sliced) == 1:
                    since_deploy_ret = 0.0

    return {
        "itd": {"return_pct": net_rets.get("all_time")},
        "7d": {"return_pct": net_rets.get("7d")},
        "24h": {"return_pct": ret_24h},
        "since_deploy": {"return_pct": since_deploy_ret},
    }


def _last_tick_before(
    ticks: tuple[list[str], list[float], list[float] | None], cutoff_ms: int
) -> tuple[str, float, float] | None:
    """``(stamp, gross, net)`` of the last tick before the cutoff; ``None`` when the ledger starts inside the window."""
    dates, gross, net = ticks
    found = None
    for i, raw in enumerate(dates):
        dt = _to_utc_dt(str(raw))
        if dt is None or int(dt.timestamp() * 1000.0) >= cutoff_ms:
            break
        found = i
    return None if found is None else (str(dates[found]), gross[found], (net or gross)[found])


def _slice_and_rebase_curve(
    curve: dict[str, Any], cutoff_ms: int, start: tuple[str, float, float] | None = None
) -> dict[str, Any]:
    """Slice a daily/intraday curve to ``>= cutoff_ms`` and rebase gross/net shares to ``1.0`` at window start.

    ``start`` is the book's last tick before the cutoff (``_last_tick_before``): the window then starts there, as its
    return does (``FundLedger.bounds``), and not at the close of that UTC day.
    """
    if cutoff_ms <= 0:
        return curve
    if start is not None and curve.get("dates"):
        stamp, gross0, net0 = start
        head = {k: list(curve.get(k) or []) for k in ("dates", "gross_shares", "net_shares")}
        # The start stands for its own day and everything before it.
        n = min(sum(str(d)[:10] <= stamp[:10] for d in head["dates"]), len(head["dates"]) - 1)
        curve = {
            **curve,
            "dates": [stamp, *head["dates"][n:]],
            "gross_shares": [gross0, *head["gross_shares"][n:]],
            "net_shares": [net0, *head["net_shares"][n:]] if isinstance(curve.get("net_shares"), list) else curve.get("net_shares"),
        }
        cutoff_ms = 1  # everything left is inside the window
    dates = list(curve.get("dates") or [])
    gross = list(curve.get("gross_shares") or [])
    net_raw = curve.get("net_shares")
    net = list(net_raw) if isinstance(net_raw, list) else None
    if not dates or len(dates) != len(gross):
        return curve
    cutoff_day = datetime.fromtimestamp(cutoff_ms / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d")
    keep_idx: list[int] = []
    for i, d in enumerate(dates):
        ds = str(d or "").strip()
        if len(ds) > 10:
            dt = _to_utc_dt(ds)
            if dt is not None and int(dt.timestamp() * 1000.0) >= cutoff_ms:
                keep_idx.append(i)
        elif ds[:10] >= cutoff_day:
            keep_idx.append(i)
    out = dict(curve)
    if not keep_idx:
        out["dates"] = []
        out["gross_shares"] = []
        if net is not None:
            out["net_shares"] = []
        out["inception_share"] = 1.0
        return out
    s_dates = [dates[i] for i in keep_idx]
    s_gross_raw = [float(gross[i]) for i in keep_idx]
    base_g = s_gross_raw[0] if (s_gross_raw and s_gross_raw[0] > 0.0) else 1.0
    out["dates"] = s_dates
    out["gross_shares"] = [round(v / base_g, 6) for v in s_gross_raw]
    if net is not None and len(net) == len(dates):
        s_net_raw = [float(net[i]) for i in keep_idx]
        base_n = s_net_raw[0] if (s_net_raw and s_net_raw[0] > 0.0) else 1.0
        out["net_shares"] = [round(v / base_n, 6) for v in s_net_raw]
    out["inception_share"] = 1.0
    return out


def shadow_book_performance(data_root: Path, strategy_id: str) -> tuple[dict[str, Any], dict[str, Any]] | None:
    """``(leaderboard row, curve)`` of a paper book outside the leaderboard (the shadow sleeves of V4 and V5)."""
    spec = STRATEGY_REGISTRY.by_analytics_id(strategy_id)
    if spec is None or not spec.state_file:
        return None
    state_path = data_root / spec.state_file
    history = calculate_share_history(
        _read_parquet_cached(state_path.with_name("ticks.parquet")),
        _read_json(state_path) or {},
        net_col=None,
        mgmt_fee_pct=1.0,
        perf_fee_pct=20.0,
        is_autopilot=False,
        today_utc=datetime.now(tz=timezone.utc).date().isoformat(),
    )
    if history is None:
        return None
    row = compute_series_performance(
        strategy_id=strategy_id,
        name=spec.display_name or strategy_id,
        category="Shadow book",
        dates=history.dates,
        gross_shares=history.gross,
        net_shares=history.net,
        equity_usd=history.equity_usd,
        mgmt_fee_pct=1.0,
        perf_fee_pct=20.0,
        is_benchmark=False,
        inception_share=1.0,
        intraday_dates=history.tick_dates or None,
        intraday_gross_shares=history.tick_gross or None,
        intraday_net_shares=history.tick_net,
    )
    dates, gross, net = _with_inception_anchor(history.dates, history.gross, history.net)
    return row, {"id": strategy_id, "dates": dates, "gross_shares": gross, "net_shares": net, "inception_share": 1.0}


def build_desk_analytics_payload(
    data_root: Path,
    *,
    window: str = "itd",
    build_sha: str | None = None,
    built_at: str | None = None,
    epoch_id: str | None = None,
) -> dict[str, Any]:
    """Assemble the complete Neutral-Trade-style ``/api/v1/analytics`` JSON payload."""
    from hl_quant.hl_diagnostics_doctor import (
        canonical_strategy_id,
        resolve_deploy_epoch,
        resolve_tier0_benchmark_apr,
        resolve_window_cutoff_ms,
        strategy_mode,
    )

    deploy_epoch = resolve_deploy_epoch(data_root, build_sha=build_sha, built_at=built_at, epoch_id=epoch_id)
    observed_ms = int(datetime.now(tz=timezone.utc).timestamp() * 1000)
    norm_window, window_cutoff_ms = resolve_window_cutoff_ms(window, now_ms=observed_ms, deploy_epoch=deploy_epoch)
    deploy_cutoff_ms = int(_f(deploy_epoch.get("cutoff_ms")))
    tier0_apr = resolve_tier0_benchmark_apr(data_root)
    eff_exp_ids = _effective_experimental_analytics_ids(data_root)
    mm_pq_dir = (
        data_root / "hl_mm_paper_queue"
        if (
            (data_root / "hl_mm_paper_queue" / "ticks.parquet").is_file()
            or (data_root / "hl_mm_paper_queue" / "summary.json").is_file()
        )
        else data_root / "hl_mm_testnet"
    )
    strategy_specs = [
        {
            "id": "autopilot",
            "name": STRATEGY_NAMES["autopilot"],
            "category": "Master Vault",
            "ticks": portfolio_store(data_root).ticks,
            "state": portfolio_store(data_root).state,
            "net_col": "net_equity_usd",
            "mgmt": FUND_MGMT_FEE_PCT,
            "perf": FUND_PERF_FEE_PCT,
        },
        {
            "id": "spot_perp",
            "name": STRATEGY_NAMES["spot_perp"],
            "category": "Market Neutral",
            "ticks": data_root / "hl_spot_perp_paper" / "ticks.parquet",
            "state": data_root / "hl_spot_perp_paper" / "state.json",
            "net_col": None,
            "mgmt": 1.0,
            "perf": 20.0,
        },
        {
            "id": "cross_dex",
            "name": STRATEGY_NAMES["cross_dex"],
            "category": "Market Neutral",
            "ticks": data_root / "hl_cross_dex_paper" / "ticks.parquet",
            "state": data_root / "hl_cross_dex_paper" / "state.json",
            "net_col": None,
            "mgmt": 1.0,
            "perf": 20.0,
        },
        {
            "id": "cex_dex_paper",
            "name": STRATEGY_NAMES["cex_dex_paper"],
            "category": "Market Neutral",
            "ticks": data_root / "hl_cex_dex_paper" / "ticks.parquet",
            "state": data_root / "hl_cex_dex_paper" / "state.json",
            "net_col": None,
            "mgmt": 1.0,
            "perf": 20.0,
        },
        {
            "id": "stat_arb_paper",
            "name": STRATEGY_NAMES["stat_arb_paper"],
            "category": "Stat-Arb",
            "ticks": data_root / "hl_stat_arb_paper" / "ticks.parquet",
            "state": data_root / "hl_stat_arb_paper" / "state.json",
            "net_col": None,
            "mgmt": 1.0,
            "perf": 20.0,
        },
        {
            "id": "hip3_paper",
            "name": STRATEGY_NAMES["hip3_paper"],
            "category": "Market Neutral",
            "ticks": data_root / "hl_hip3_paper" / "ticks.parquet",
            "state": data_root / "hl_hip3_paper" / "state.json",
            "net_col": None,
            "mgmt": 1.0,
            "perf": 20.0,
        },
        {
            "id": "boros_paper",
            "name": STRATEGY_NAMES["boros_paper"],
            "category": "Market Neutral",
            "ticks": data_root / "hl_boros_paper" / "ticks.parquet",
            "state": data_root / "hl_boros_paper" / "state.json",
            "net_col": None,
            "mgmt": 1.0,
            "perf": 20.0,
        },
        {
            "id": "micro_alpha_paper",
            "name": STRATEGY_NAMES["micro_alpha_paper"],
            "category": "Market Neutral",
            "ticks": data_root / "hl_micro_alpha_paper" / "ticks.parquet",
            "state": data_root / "hl_micro_alpha_paper" / "state.json",
            "net_col": None,
            "mgmt": 1.0,
            "perf": 20.0,
        },
        {
            "id": "xsec_alpha_paper",
            "name": STRATEGY_NAMES["xsec_alpha_paper"],
            "category": "Market Neutral",
            "ticks": data_root / "hl_xsec_alpha_paper" / "ticks.parquet",
            "state": data_root / "hl_xsec_alpha_paper" / "state.json",
            "net_col": None,
            "mgmt": 1.0,
            "perf": 20.0,
        },
        {
            "id": "xs_funding_shock_paper",
            "name": STRATEGY_NAMES["xs_funding_shock_paper"],
            "category": "Market Neutral",
            "ticks": data_root / "hl_xs_funding_shock_paper" / "ticks.parquet",
            "state": data_root / "hl_xs_funding_shock_paper" / "state.json",
            "net_col": None,
            "mgmt": 1.0,
            "perf": 20.0,
        },
        {
            "id": "xs_session_vol_paper",
            "name": STRATEGY_NAMES["xs_session_vol_paper"],
            "category": "Market Neutral",
            "ticks": data_root / "hl_xs_session_vol_paper" / "ticks.parquet",
            "state": data_root / "hl_xs_session_vol_paper" / "state.json",
            "net_col": None,
            "mgmt": 1.0,
            "perf": 20.0,
        },
        {
            "id": "xs_clv_pressure_paper",
            "name": STRATEGY_NAMES["xs_clv_pressure_paper"],
            "category": "Market Neutral",
            "ticks": data_root / "hl_xs_clv_pressure_paper" / "ticks.parquet",
            "state": data_root / "hl_xs_clv_pressure_paper" / "state.json",
            "net_col": None,
            "mgmt": 1.0,
            "perf": 20.0,
        },
        {
            "id": "xs_funding_vr_paper",
            "name": STRATEGY_NAMES["xs_funding_vr_paper"],
            "category": "Market Neutral",
            "ticks": data_root / "hl_xs_funding_vr_paper" / "ticks.parquet",
            "state": data_root / "hl_xs_funding_vr_paper" / "state.json",
            "net_col": None,
            "mgmt": 1.0,
            "perf": 20.0,
        },
        {
            "id": "listing_short_paper",
            "name": STRATEGY_NAMES["listing_short_paper"],
            "category": "Event Driven",
            "ticks": data_root / "hl_listing_short_paper" / "ticks.parquet",
            "state": data_root / "hl_listing_short_paper" / "state.json",
            "net_col": None,
            "mgmt": 1.0,
            "perf": 20.0,
        },
        {
            "id": "promoted_alpha_pool_paper",
            "name": STRATEGY_NAMES["promoted_alpha_pool_paper"],
            "category": "Market Neutral",
            "ticks": data_root / "hl_promoted_alpha_pool_paper" / "ticks.parquet",
            "state": data_root / "hl_promoted_alpha_pool_paper" / "state.json",
            "net_col": None,
            "mgmt": 1.0,
            "perf": 20.0,
        },
        {
            "id": "metamodel",
            "name": STRATEGY_NAMES["metamodel"],
            "category": "Market Neutral (Obs)",
            "ticks": data_root / "hl_metamodel" / "ticks.parquet",
            "state": data_root / "hl_metamodel" / "state.json",
            "net_col": None,
            "mgmt": 1.0,
            "perf": 20.0,
        },
        {
            "id": "mm_paper_queue",
            "name": STRATEGY_NAMES["mm_paper_queue"],
            "category": "Experiments",
            "ticks": mm_pq_dir / "ticks.parquet",
            "state": mm_pq_dir / "summary.json",
            "net_col": None,
            "mgmt": 0.0,
            "perf": 0.0,
        },
    ]

    leaderboard: list[dict[str, Any]] = []
    curves: dict[str, dict[str, Any]] = {}
    intraday_map: dict[str, tuple[list[str], list[float]]] = {}
    window_ticks: dict[str, tuple[list[str], list[float], list[float] | None]] = {}
    corr_inputs: dict[str, pd.Series] = {}
    ols_strat_inputs: dict[str, tuple[str, pd.Series]] = {}
    parquet_cache: dict[Path, pd.DataFrame] = {}

    fund = None
    today_utc = datetime.now(tz=timezone.utc).date().isoformat()
    for spec in strategy_specs:
        st_spec = _read_json(spec["state"]) or {}
        ticks = _read_parquet_cached(spec["ticks"], parquet_cache)
        if ticks is None and spec["ticks"].is_file():
            continue  # An unreadable ledger is not an empty, newly launched strategy.
        history = calculate_share_history(
            ticks,
            st_spec,
            net_col=spec["net_col"],
            mgmt_fee_pct=spec["mgmt"],
            perf_fee_pct=spec["perf"],
            is_autopilot=spec["id"] == "autopilot",
            today_utc=today_utc,
        )
        if history is None:
            continue
        if spec["id"] == "autopilot":
            fund = history.fund
        dates, gross_s, net_s = history.dates, history.gross, history.net
        intra_dates, intra_g, intra_n = history.tick_dates, history.tick_gross, history.tick_net
        row = compute_series_performance(
            strategy_id=spec["id"],
            name=spec["name"],
            category=spec["category"],
            dates=dates,
            gross_shares=gross_s,
            net_shares=net_s,
            equity_usd=history.equity_usd,
            mgmt_fee_pct=spec["mgmt"],
            perf_fee_pct=spec["perf"],
            is_benchmark=False,
            inception_share=1.0,
            intraday_dates=intra_dates or None,
            intraday_gross_shares=intra_g or None,
            intraday_net_shares=intra_n,
        )
        row["is_experimental"] = bool(spec["id"] in eff_exp_ids)
        leaderboard.append(row)
        if intra_dates and (intra_n or intra_g):
            intraday_map[spec["id"]] = (list(intra_dates), list(intra_n or intra_g))
            window_ticks[spec["id"]] = (list(intra_dates), list(intra_g), list(intra_n) if intra_n else None)
        curve_dates, curve_g, curve_n = _with_inception_anchor(dates, gross_s, net_s)
        curves[spec["id"]] = {
            "id": spec["id"],
            "strategy_id": canonical_strategy_id(spec["id"]),
            "mode": strategy_mode(spec["id"]),
            "name": spec["name"],
            "category": spec["category"],
            "is_benchmark": False,
            "is_experimental": bool(spec["id"] in eff_exp_ids),
            "dates": curve_dates,
            "gross_shares": curve_g,
            "net_shares": curve_n,
            "inception_share": 1.0,
        }
        # Normalize date index to YYYY-MM-DD for cross-strategy correlation & benchmark OLS
        day_keys = [d[:10] for d in dates]
        ser = pd.Series(gross_s, index=day_keys).groupby(level=0).last()
        corr_inputs[spec["id"]] = ser
        ols_strat_inputs[spec["id"]] = (spec["name"], ser)

    ap_doc_cta = _read_json(portfolio_store(data_root).state)
    if isinstance(ap_doc_cta, dict):
        cta_st = dict_or_empty(ap_doc_cta.get("cta_state"))
        cta_alloc = _f((ap_doc_cta.get("sleeve_allocations_usd") or {}).get("crisis_cta"))
        cta_pnl = _f(cta_st.get("cum_pnl_usd"))
        cta_weights = dict_or_empty(cta_st.get("weights"))
        if cta_alloc > 0.0 or cta_pnl != 0.0 or cta_weights:
            cta_eq = round(cta_alloc, 2) if cta_alloc > 0.0 else round(max(0.0, cta_pnl), 2)
            cta_base = max(cta_alloc - cta_pnl, 1.0) if cta_alloc > 0.0 else 1.0
            cta_ret = round((cta_pnl / cta_base) * 100.0, 2) if cta_alloc > 0.0 else 0.0
            cta_share = round(1.0 + (cta_ret / 100.0), 6)
            cta_ts = int(_f(ap_doc_cta.get("last_tick_ms")))
            cta_day = (
                datetime.fromtimestamp(cta_ts / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d")
                if cta_ts > 0
                else datetime.now(tz=timezone.utc).strftime("%Y-%m-%d")
            )
            cta_dates: list[str] = [cta_day]
            cta_shares: list[float] = [cta_share]
            cta_intra_dates: list[str] = []
            cta_intra_shares: list[float] = []
            has_compounded_cta = False
            ap_ticks_cta = _read_parquet_cached(portfolio_store(data_root).ticks, parquet_cache)
            if ap_ticks_cta is not None and not ap_ticks_cta.empty:
                ts_col_cta = next((c for c in ("tick_ms", "ts_ms") if c in ap_ticks_cta.columns), None)
                if ts_col_cta:
                    if "cta_net_ret_pct" in ap_ticks_cta.columns:
                        cta_df = ap_ticks_cta[[ts_col_cta, "cta_net_ret_pct"]].copy()
                        cta_df[ts_col_cta] = pd.to_numeric(cta_df[ts_col_cta], errors="coerce")
                        cta_df["cta_net_ret_pct"] = pd.to_numeric(cta_df["cta_net_ret_pct"], errors="coerce")
                        cta_df = cta_df.dropna(subset=[ts_col_cta])
                        cta_df = cta_df[cta_df[ts_col_cta] > 0.0].sort_values(ts_col_cta).drop_duplicates(subset=[ts_col_cta], keep="last")
                        finite_rets = cta_df["cta_net_ret_pct"].dropna()
                        has_nonzero_cta = bool((finite_rets.abs() > 1e-12).any()) if not finite_rets.empty else False
                        if not cta_df.empty and (has_nonzero_cta or abs(cta_pnl) <= 1e-9):
                            comp_share = 1.0
                            day_close_map: dict[str, float] = {}
                            for row_ts, row_ret in zip(
                                cta_df[ts_col_cta].tolist(),
                                cta_df["cta_net_ret_pct"].tolist(),
                                strict=False,
                            ):
                                ms_i = int(_f(row_ts))
                                if ms_i <= 0:
                                    continue
                                r_pct = _f(row_ret, 0.0)
                                comp_share *= max(0.01, 1.0 + (r_pct / 100.0))
                                sh_val = round(comp_share, 6)
                                dt_u = datetime.fromtimestamp(ms_i / 1000.0, tz=timezone.utc)
                                day_close_map[dt_u.strftime("%Y-%m-%d")] = sh_val
                                cta_intra_dates.append(dt_u.isoformat())
                                cta_intra_shares.append(sh_val)
                            if day_close_map:
                                cta_dates = sorted(day_close_map.keys())
                                cta_shares = [day_close_map[d] for d in cta_dates]
                                if cta_day and cta_dates[-1] < cta_day:
                                    cta_dates.append(cta_day)
                                    cta_shares.append(cta_shares[-1])
                                has_compounded_cta = True
                    if not has_compounded_cta:
                        raw_days = sorted(
                            {
                                datetime.fromtimestamp(int(ms) / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d")
                                for ms in ap_ticks_cta[ts_col_cta].dropna().tolist()
                                if _f(ms) > 0.0
                            }
                        )
                        if cta_day and (not raw_days or raw_days[-1] < cta_day):
                            raw_days.append(cta_day)
                        if len(raw_days) >= 2:
                            cta_dates = raw_days
                            n_d = len(raw_days)
                            cta_shares = [
                                round(1.0 + ((cta_share - 1.0) * (idx / max(n_d - 1, 1))), 6)
                                for idx in range(n_d)
                            ]
            cta_row = compute_series_performance(
                strategy_id="crisis_cta",
                name=STRATEGY_NAMES["crisis_cta"],
                category="Directional CTA",
                dates=cta_dates,
                gross_shares=cta_shares,
                net_shares=cta_shares,
                equity_usd=cta_eq,
                mgmt_fee_pct=0.0,
                perf_fee_pct=0.0,
                is_benchmark=False,
                inception_share=1.0,
                intraday_dates=cta_intra_dates or None,
                intraday_gross_shares=cta_intra_shares or None,
                intraday_net_shares=cta_intra_shares or None,
            )
            cta_row["fee_schedule"] = "Internal Autopilot Sleeve"
            cta_row["is_experimental"] = False
            if not has_compounded_cta:
                cta_row["gross_returns"]["all_time"] = cta_ret
                cta_row["net_returns"]["all_time"] = cta_ret
            leaderboard.append(cta_row)
            if cta_intra_dates and cta_intra_shares:
                intraday_map["crisis_cta"] = (list(cta_intra_dates), list(cta_intra_shares))
                window_ticks["crisis_cta"] = (list(cta_intra_dates), list(cta_intra_shares), None)
            cta_c_dates, cta_c_g, cta_c_n = _with_inception_anchor(cta_dates, cta_shares, cta_shares)
            curves["crisis_cta"] = {
                "id": "crisis_cta",
                "strategy_id": canonical_strategy_id("crisis_cta"),
                "mode": strategy_mode("crisis_cta"),
                "name": STRATEGY_NAMES["crisis_cta"],
                "category": "Directional CTA",
                "is_benchmark": False,
                "is_experimental": False,
                "dates": cta_c_dates,
                "gross_shares": cta_c_g,
                "net_shares": cta_c_n,
                "inception_share": 1.0,
            }
            if len(cta_dates) >= 2:
                cta_ser = pd.Series(cta_shares, index=[d[:10] for d in cta_dates]).groupby(level=0).last()
                corr_inputs["crisis_cta"] = cta_ser
                ols_strat_inputs["crisis_cta"] = (STRATEGY_NAMES["crisis_cta"], cta_ser)

    tn_dates, tn_gross, tn_intra_d, tn_intra_g, tn_eq, tn_persisted_dd, tn_persisted_cur_dd = _load_testnet_live_series(
        data_root
    )
    if tn_dates and tn_gross:
        tn_row = compute_series_performance(
            strategy_id="testnet_alo_live",
            name=STRATEGY_NAMES["testnet_alo_live"],
            category="Live Testnet",
            dates=tn_dates,
            gross_shares=tn_gross,
            net_shares=tn_gross,
            equity_usd=tn_eq,
            mgmt_fee_pct=0.0,
            perf_fee_pct=0.0,
            is_benchmark=False,
            inception_share=1.0,
            intraday_dates=tn_intra_d or None,
            intraday_gross_shares=tn_intra_g or None,
            intraday_net_shares=tn_intra_g or None,
        )
        tn_row["fee_schedule"] = "Live Testnet (Maker ALO)"
        if tn_persisted_cur_dd > _f(tn_row.get("current_dd_gross_pct")):
            tn_row["current_dd_gross_pct"] = tn_persisted_cur_dd
            tn_row["current_dd_net_pct"] = tn_persisted_cur_dd
        eff_tn_max_dd = max(tn_persisted_dd, _f(tn_row.get("current_dd_gross_pct")))
        if eff_tn_max_dd > _f(tn_row.get("max_dd_gross_pct")):
            tn_row["max_dd_gross_pct"] = eff_tn_max_dd
            tn_row["max_dd_net_pct"] = eff_tn_max_dd
        tn_row["is_experimental"] = True
        leaderboard.append(tn_row)
        if tn_intra_d and tn_intra_g:
            intraday_map["testnet_alo_live"] = (list(tn_intra_d), list(tn_intra_g))
            window_ticks["testnet_alo_live"] = (list(tn_intra_d), list(tn_intra_g), None)
        tn_c_dates, tn_c_g, tn_c_n = _with_inception_anchor(tn_dates, tn_gross, tn_gross)
        curves["testnet_alo_live"] = {
            "id": "testnet_alo_live",
            "strategy_id": canonical_strategy_id("testnet_alo_live"),
            "mode": strategy_mode("testnet_alo_live"),
            "name": STRATEGY_NAMES["testnet_alo_live"],
            "category": "Live Testnet",
            "is_benchmark": False,
            "is_experimental": True,
            "dates": tn_c_dates,
            "gross_shares": tn_c_g,
            "net_shares": tn_c_n,
            "inception_share": 1.0,
        }
        tn_day_keys = [d[:10] for d in tn_dates]
        tn_ser = pd.Series(tn_gross, index=tn_day_keys).groupby(level=0).last()
        corr_inputs["testnet_alo_live"] = tn_ser
        ols_strat_inputs["testnet_alo_live"] = (STRATEGY_NAMES["testnet_alo_live"], tn_ser)

    # Buy & Hold benchmarks (no fees), aligned to latest observed strategy UTC calendar day
    latest_strat_day = max(
        (str(ser.index[-1]) for ser in corr_inputs.values() if not ser.empty),
        default=None,
    )
    benchmarks = _load_benchmarks(data_root, latest_strat_day=latest_strat_day)
    market_exposure: dict[str, Any] = {}
    for sym, (b_dates, b_closes) in benchmarks.items():
        b_id = f"bench_{sym.lower()}"
        base_px = b_closes[0]
        b_shares = [round(px / base_px, 6) for px in b_closes]
        b_row = compute_series_performance(
            strategy_id=b_id,
            name=f"{sym} (Buy & Hold)",
            category="Benchmark",
            dates=b_dates,
            gross_shares=b_shares,
            net_shares=b_shares,
            equity_usd=None,  # a buy & hold benchmark has no NAV; its price is in spot_price_usd
            mgmt_fee_pct=0.0,
            perf_fee_pct=0.0,
            is_benchmark=True,
        )
        b_row["spot_price_usd"] = round(b_closes[-1], 4)
        leaderboard.append(b_row)
        curves[b_id] = {
            "id": b_id,
            "name": f"{sym} (Buy & Hold)",
            "category": "Benchmark",
            "is_benchmark": True,
            "dates": b_dates,
            "gross_shares": b_shares,
            "net_shares": b_shares,
        }
        if sym in ("BTC", "ETH", "HYPE", "PAXG"):
            f_ser = pd.Series(b_shares, index=[d[:10] for d in b_dates]).groupby(level=0).last()
            market_exposure[sym] = compute_ols_market_exposure(
                ols_strat_inputs, f_ser, factor_name=sym
            )

    correlation = compute_correlation_matrix(corr_inputs)
    correlation["labels"] = {row["id"]: row["name"] for row in leaderboard if row["id"] in corr_inputs}
    risk_exposure = build_consolidated_risk_exposure(data_root, parquet_cache=parquet_cache)

    btc_exp_by_id = {
        str(erow["id"]): erow
        for erow in ((market_exposure.get("BTC") or {}).get("rows") or [])
        if isinstance(erow, dict) and erow.get("id")
    }
    nav_guards_by_id = {
        str(lrow["id"]): int(_f(lrow.get("nav_guard_triggers")))
        for lrow in (risk_exposure.get("leverage_by_strategy") or [])
        if isinstance(lrow, dict) and lrow.get("id")
    }
    net_exp_by_id = {
        str(lrow["id"]): lrow.get("net_exposure_pct")
        for lrow in (risk_exposure.get("leverage_by_strategy") or [])
        if isinstance(lrow, dict) and lrow.get("id") and lrow.get("net_exposure_pct") is not None
    }

    child_caps: dict[str, float] = {}
    strategy_readiness: list[dict[str, Any]] = []
    # Pass 1: non-autopilot strategies so autopilot can sum child capacities
    for row in leaderboard:
        if row.get("is_benchmark") or row.get("id") == "autopilot":
            continue
        rid = str(row["id"])
        neutrality_audit = _compute_row_neutrality_audit(
            data_root,
            rid,
            row,
            btc_exposure=btc_exp_by_id.get(rid),
            net_exposure_pct=net_exp_by_id.get(rid),
            parquet_cache=parquet_cache,
        )
        row["neutrality_audit"] = neutrality_audit
        row_for_rd = (
            {**row, "net_exposure_pct": net_exp_by_id[rid]}
            if rid in net_exp_by_id and row.get("net_delta_pct") is None and row.get("net_exposure_pct") is None
            else row
        )
        rd, cap = compute_strategy_readiness_and_capacity(
            data_root,
            row_for_rd,
            btc_exposure=btc_exp_by_id.get(rid),
            nav_guard_triggers=nav_guards_by_id.get(rid, 0),
            parquet_cache=parquet_cache,
        )
        row["readiness"] = rd
        row["capacity"] = cap
        row["strategy_id"] = canonical_strategy_id(rid)
        row["mode"] = strategy_mode(rid)
        row["metrics_by_window"] = _compute_metrics_by_window(
            row, curves.get(rid), deploy_cutoff_ms, intraday=intraday_map.get(rid)
        )
        idle_drag, cap_eff = _compute_row_idle_cash_and_capital_eff(data_root, rid, tier0_apr)
        if idle_drag is not None:
            row["idle_cash_drag"] = idle_drag
        if cap_eff is not None:
            row["capital_efficiency"] = cap_eff
        row["pnl_bridge"] = _compute_row_pnl_bridge(
            data_root, rid, row, tier0_apr=tier0_apr, parquet_cache=parquet_cache
        )
        if rid == "micro_alpha_paper":
            ma_st = _read_json(data_root / "hl_micro_alpha_paper" / "state.json") or {}
            ma_sum = dict_or_empty(ma_st.get("summary"))
            raw_unh = max(0.0, _f(ma_st.get("avg_unhedged_beta_usd"), _f(ma_sum.get("avg_unhedged_beta_usd"), 0.0)))
            row["avg_unhedged_beta_usd"] = round(
                raw_unh if raw_unh > 0.0 else float(neutrality_audit["max_net_directional_usd_24h"]),
                4,
            )
        if _f(cap.get("allocated_usd")) > 0.0:  # only the books the fund holds carry its capacity
            child_caps[rid] = _f(cap.get("capacity_cap_usd"))
        strategy_readiness.append(
            {
                "id": rid,
                "strategy_id": canonical_strategy_id(rid),
                "mode": strategy_mode(rid),
                "name": row["name"],
                "is_experimental": bool(rid in eff_exp_ids),
                **rd,
                **cap,
            }
        )

    # Pass 2: autopilot master vault + compounding historical Tier-0 benchmark comparison
    tier0_benchmark: dict[str, Any] | None = None
    for row in leaderboard:
        if row.get("id") == "autopilot":
            row["neutrality_audit"] = _compute_row_neutrality_audit(
                data_root,
                "autopilot",
                row,
                btc_exposure=btc_exp_by_id.get("autopilot"),
                net_exposure_pct=net_exp_by_id.get("autopilot"),
                parquet_cache=parquet_cache,
            )
            rd, cap = compute_strategy_readiness_and_capacity(
                data_root,
                row,
                btc_exposure=btc_exp_by_id.get("autopilot"),
                nav_guard_triggers=nav_guards_by_id.get("autopilot", 0),
                parquet_cache=parquet_cache,
                child_caps=child_caps,
            )
            row["readiness"] = rd
            row["capacity"] = cap
            row["strategy_id"] = "autopilot"
            row["mode"] = "paper"
            # ``equity_usd`` stays the gross NAV; pages show the net one, after the fund's fees.
            row["gross_equity_usd"] = row.get("equity_usd")
            row["net_equity_usd"] = round(fund_net, 2) if (fund_net := _f((ap_doc_cta or {}).get("net_equity_usd"))) > 0.0 else None
            row["metrics_by_window"] = _compute_metrics_by_window(
                row, curves.get("autopilot"), deploy_cutoff_ms, intraday=intraday_map.get("autopilot")
            )
            row["pnl_bridge"] = _compute_row_pnl_bridge(
                data_root, "autopilot", row, tier0_apr=tier0_apr, parquet_cache=parquet_cache
            )
            # Compute historical compounding Tier-0 lending benchmark over Autopilot's observed tick span
            ap_ticks_df = _read_parquet_cached(portfolio_store(data_root).ticks, parquet_cache)
            # Match the P&L board's inclusive, request-relative windows even between fund ticks.
            for period in ("24h", "7d"):
                _, cutoff = resolve_window_cutoff_ms(period, now_ms=observed_ms)
                bounds = fund.bounds(cutoff, require_full=True) if fund else None
                net_pct = (bounds[1] / bounds[0] - 1.0) * 100 if bounds and bounds[0] > 0 else None
                row["metrics_by_window"][period]["return_pct"] = round(net_pct, 4) if net_pct is not None else None
                if period == "7d":
                    gross = fund.bounds(cutoff, gross=True, require_full=True) if fund else None
                    row["net_returns"][period] = round(net_pct, 2) if net_pct is not None else None
                    row["gross_returns"][period] = (
                        round((gross[1] / gross[0] - 1.0) * 100, 2) if gross and gross[0] > 0 else None
                    )
            ap_st_t0 = _read_json(portfolio_store(data_root).state) or {}
            ap_start_cap = max(_f(ap_st_t0.get("starting_capital_usd"), 250_000.0), 1.0)
            ap_net_eq = _f(ap_st_t0.get("net_equity_usd"), _f(row.get("equity_usd"), ap_start_cap))
            ap_net_ret_pct = ((ap_net_eq / ap_start_cap) - 1.0) * 100.0
            bench_share = 1.0
            total_t0_hours = 0.0
            measured_t0_hours = 0.0
            weighted_apr_sum = 0.0
            if ap_ticks_df is not None and len(ap_ticks_df) >= 2:
                ts_col_t0 = "tick_ms" if "tick_ms" in ap_ticks_df.columns else ("ts_ms" if "ts_ms" in ap_ticks_df.columns else None)
                if ts_col_t0:
                    df_t0 = ap_ticks_df.sort_values(ts_col_t0)
                    ts_vals = df_t0[ts_col_t0].astype(float).tolist()
                    has_t0_col = "tier0_lending_apr_pct" in df_t0.columns
                    apr_vals = df_t0["tier0_lending_apr_pct"].tolist() if has_t0_col else [None] * len(ts_vals)
                    rates_t0 = tier0_rates(apr_vals, tier0_apr)
                    for idx_t in range(1, len(ts_vals)):
                        dt_h = max(0.0, (ts_vals[idx_t] - ts_vals[idx_t - 1]) / 3_600_000.0)
                        if dt_h <= 0.0:
                            continue
                        r_apr = _f(apr_vals[idx_t], 0.0) if has_t0_col else 0.0
                        # Always integrate full elapsed horizon; only count contiguous intervals (<= 7d) with recorded rates as measured.
                        eff_r_apr = rates_t0[idx_t]
                        if r_apr > 0.0 and dt_h <= 168.0:
                            measured_t0_hours += dt_h
                        bench_share *= 1.0 + (eff_r_apr / 100.0) * (dt_h / 8760.0)
                        total_t0_hours += dt_h
                        weighted_apr_sum += eff_r_apr * dt_h
            t0_days = total_t0_hours / 24.0
            if t0_days <= 0.0:
                t0_days = max(0.0, _f(row.get("days_tracked"), 0.0))
                if t0_days > 0.0:
                    bench_share = 1.0 + (tier0_apr / 100.0) * (t0_days / 365.0)
                    weighted_apr_sum = tier0_apr * (t0_days * 24.0)
                    total_t0_hours = t0_days * 24.0
            t0_ret_pct = (bench_share - 1.0) * 100.0
            excess_ret_pct = ap_net_ret_pct - t0_ret_pct
            excess_apr_pct = (excess_ret_pct * (365.0 / t0_days)) if t0_days >= 1.0 else None
            avg_t0_apr = (weighted_apr_sum / total_t0_hours) if total_t0_hours > 0.0 else tier0_apr
            hist_cov_pct = round((measured_t0_hours / total_t0_hours) * 100.0, 1) if total_t0_hours > 0.0 else 0.0
            if hist_cov_pct >= 99.0:
                t0_rate_source = "historical_ticks"
            elif hist_cov_pct > 0.0:
                t0_rate_source = "mixed_historical_and_fallback"
            else:
                t0_rate_source = "fallback_current_rate"
            tier0_benchmark = {
                "benchmark_id": "bench_tier0",
                "rate_source": t0_rate_source,
                "historical_rate_coverage_pct": hist_cov_pct,
                "starting_capital_usd": round(ap_start_cap, 2),
                "tier0_benchmark_equity_usd": round(ap_start_cap * bench_share, 2),
                "autopilot_net_equity_usd": round(ap_net_eq, 2),
                "days_observed": round(t0_days, 3),
                "avg_tier0_apr_pct": round(avg_t0_apr, 3),
                "tier0_benchmark_return_pct": round(t0_ret_pct, 4),
                "autopilot_net_return_pct": round(ap_net_ret_pct, 4),
                "excess_return_vs_tier0_pct": round(excess_ret_pct, 4),
                "excess_pnl_vs_tier0_usd": round(ap_net_eq - ap_start_cap * bench_share, 2),
                "excess_alpha_vs_tier0_apr_pct": round(excess_apr_pct, 2) if excess_apr_pct is not None else None,
                "beats_tier0_benchmark": bool(excess_ret_pct > 0.0),
            }
            row["tier0_benchmark"] = tier0_benchmark
            strategy_readiness.insert(
                0,
                {
                    "id": "autopilot",
                    "strategy_id": "autopilot",
                    "mode": "paper",
                    "name": row["name"],
                    "is_experimental": False,
                    **rd,
                    **cap,
                },
            )
        elif row.get("is_benchmark"):
            row["strategy_id"] = str(row.get("id") or "")
            row["mode"] = "benchmark"

    window_applied = norm_window == "itd"
    if window_cutoff_ms > 0:
        starts = {cid: _last_tick_before(ticks, window_cutoff_ms) for cid, ticks in window_ticks.items()}
        curves = {cid: _slice_and_rebase_curve(c_doc, window_cutoff_ms, starts.get(cid)) for cid, c_doc in curves.items()}
        # Slice Tier-0 benchmark and attach windowed return summary on leaderboard rows when
        # window != "itd", keeping window=itd payloads byte-identical for golden tests.
        for lrow in leaderboard:
            if not isinstance(lrow, dict) or lrow.get("is_benchmark"):
                continue
            mbw = dict_or_empty(lrow.get("metrics_by_window"))
            w_entry = dict_or_empty(mbw.get(norm_window))
            w_ret = w_entry.get("return_pct")
            if w_ret is None or starts.get(str(lrow.get("id") or "")) is not None:  # one start for curve and return
                c_sliced = curves.get(str(lrow.get("id") or ""))
                if isinstance(c_sliced, dict):
                    s_ns = c_sliced.get("net_shares") or c_sliced.get("gross_shares") or []
                    if len(s_ns) >= 2 and _f(s_ns[0]) > 0.0:
                        w_ret = round(((_f(s_ns[-1]) / _f(s_ns[0])) - 1.0) * 100.0, 4)
            lrow["window"] = norm_window
            lrow["window_return_pct"] = w_ret
        if isinstance(tier0_benchmark, dict):
            ap_ticks_win = _read_parquet_cached(portfolio_store(data_root).ticks, parquet_cache)
            if ap_ticks_win is not None and not ap_ticks_win.empty:
                ts_col_w = "tick_ms" if "tick_ms" in ap_ticks_win.columns else ("ts_ms" if "ts_ms" in ap_ticks_win.columns else None)
                if ts_col_w is not None:
                    df_w_all = ap_ticks_win.copy()
                    df_w_all[ts_col_w] = pd.to_numeric(df_w_all[ts_col_w], errors="coerce")
                    df_w_all = df_w_all.dropna(subset=[ts_col_w]).sort_values(ts_col_w)
                    has_t0_w = "tier0_lending_apr_pct" in df_w_all.columns
                    recorded_w = df_w_all["tier0_lending_apr_pct"].tolist() if has_t0_w else [None] * len(df_w_all)
                    df_w_all["_tier0_rate"] = tier0_rates(recorded_w, tier0_apr)
                    before_w = df_w_all[df_w_all[ts_col_w] < float(window_cutoff_ms)]
                    in_w = df_w_all[df_w_all[ts_col_w] >= float(window_cutoff_ms)]
                    df_w = pd.concat([before_w.tail(1), in_w], ignore_index=True) if (not before_w.empty and not in_w.empty) else in_w
                    if len(df_w) >= 2:
                        ts_w = df_w[ts_col_w].astype(float).tolist()
                        rates_w = df_w["_tier0_rate"].tolist()
                        apr_w = df_w["tier0_lending_apr_pct"].tolist() if has_t0_w else [None] * len(ts_w)
                        w_share = 1.0
                        w_tot_h = 0.0
                        w_meas_h = 0.0
                        w_apr_sum = 0.0
                        for idx_w in range(1, len(ts_w)):
                            dt_h = max(0.0, (ts_w[idx_w] - ts_w[idx_w - 1]) / 3_600_000.0)
                            if dt_h <= 0.0:
                                continue
                            r_apr = _f(apr_w[idx_w], 0.0) if has_t0_w else 0.0
                            eff_r = rates_w[idx_w]
                            if r_apr > 0.0 and dt_h <= 168.0:
                                w_meas_h += dt_h
                            w_share *= 1.0 + (eff_r / 100.0) * (dt_h / 8760.0)
                            w_tot_h += dt_h
                            w_apr_sum += eff_r * dt_h
                        w_eq_col = "net_equity_usd" if "net_equity_usd" in df_w.columns else ("equity_usd" if "equity_usd" in df_w.columns else None)
                        w_start_eq = _f(df_w[w_eq_col].iloc[0], 0.0) if w_eq_col else 0.0
                        w_end_eq = _f(df_w[w_eq_col].iloc[-1], w_start_eq) if w_eq_col else w_start_eq
                        if w_start_eq > 0.0 and w_tot_h > 0.0:
                            w_days = w_tot_h / 24.0
                            w_t0_ret = (w_share - 1.0) * 100.0
                            w_ap_ret = ((w_end_eq / w_start_eq) - 1.0) * 100.0
                            w_exc_ret = w_ap_ret - w_t0_ret
                            w_exc_apr = (w_exc_ret * (365.0 / w_days)) if w_days >= 1.0 else None
                            w_avg_apr = w_apr_sum / w_tot_h
                            w_cov = round((w_meas_h / w_tot_h) * 100.0, 1)
                            tier0_benchmark = {
                                **tier0_benchmark,
                                "window": norm_window,
                                "starting_capital_usd": round(w_start_eq, 2),
                                "tier0_benchmark_equity_usd": round(w_start_eq * w_share, 2),
                                "autopilot_net_equity_usd": round(w_end_eq, 2),
                                "days_observed": round(w_days, 3),
                                "avg_tier0_apr_pct": round(w_avg_apr, 3),
                                "historical_rate_coverage_pct": w_cov,
                                "tier0_benchmark_return_pct": round(w_t0_ret, 4),
                                "autopilot_net_return_pct": round(w_ap_ret, 4),
                                "excess_return_vs_tier0_pct": round(w_exc_ret, 4),
                                "excess_pnl_vs_tier0_usd": round(w_end_eq - w_start_eq * w_share, 2),
                                "excess_alpha_vs_tier0_apr_pct": round(w_exc_apr, 2) if w_exc_apr is not None else None,
                                "beats_tier0_benchmark": bool(w_exc_ret > 0.0),
                            }
                            for lrow in leaderboard:
                                if isinstance(lrow, dict) and lrow.get("id") == "autopilot":
                                    lrow["tier0_benchmark"] = tier0_benchmark
                                    break
        window_applied = True

    return {
        "generated_at_utc": datetime.now(tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "window": norm_window,
        "window_applied": window_applied,
        "window_cutoff_ms": window_cutoff_ms,
        "deploy_epoch": deploy_epoch,
        "tier0_benchmark": tier0_benchmark,
        "methodology": {
            "sharpe_sortino_window_days": 90,
            "sharpe_min_elapsed_days": MIN_SHARPE_DAYS,
            "annualization_basis_days": 365,
            "negative_returns_annualized": False,
            "apy_min_elapsed_days": MIN_APY_DAYS,
            "return_anchor": "Strategies: inception share 1.0 = starting_capital_usd (prepended to curves); benchmarks: first close",
            "negative_apy": "null — negative period returns are reported only under *_returns",
            "dd_recovery_days": "Longest completed peak-to-recovery span (null if none); open drawdowns in current_underwater_days",
            "days_tracked": "Distinct UTC calendar days with observations (not tick count)",
            "net_fee_model": "Continuous annual management fee + quarterly High-Water Mark (HWM) performance fee on net NAV",
            "correlation_method": "Pearson rho on overlapping UTC daily log returns (lower-triangular)",
            "ols_method": "Daily simple-return OLS y = alpha + beta * factor (annualized alpha = 365 * alpha_daily)",
        },
        "leaderboard": leaderboard,
        "curves": curves,
        "correlation": correlation,
        "market_exposure": market_exposure,
        "risk_exposure": risk_exposure,
        "strategy_readiness": strategy_readiness,
    }
