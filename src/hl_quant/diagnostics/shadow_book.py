"""Performance of the paper books the desk leaderboard does not list (the shadow sleeves of V4 and V5)."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from hl_quant.analytics.performance import _with_inception_anchor, compute_series_performance
from hl_quant.common.io import read_json_safe
from hl_quant.common.parquet import read_parquet_cached
from hl_quant.domain.share_history import calculate_share_history
from hl_quant.domain.strategy_registry import STRATEGY_REGISTRY


def shadow_book_performance(data_root: Path, strategy_id: str) -> tuple[dict[str, Any], dict[str, Any]] | None:
    """``(leaderboard row, curve)`` of a paper book outside the leaderboard (the shadow sleeves of V4 and V5)."""
    spec = STRATEGY_REGISTRY.by_analytics_id(strategy_id)
    if spec is None or not spec.state_file:
        return None
    state_path = data_root / spec.state_file
    history = calculate_share_history(
        read_parquet_cached(state_path.with_name("ticks.parquet")),
        read_json_safe(state_path) or {},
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


def with_shadow_book(data_root: Path, strategy_id: str, analytics: dict[str, Any]) -> dict[str, Any]:
    """``analytics`` plus this book's own row and curve when the leaderboard does not list it."""
    if any(r.get("id") == strategy_id for r in analytics.get("leaderboard") or []):
        return analytics
    book = shadow_book_performance(data_root, strategy_id)
    if book is None:
        return analytics
    row, curve = book
    return {
        **analytics,
        "leaderboard": [*(analytics.get("leaderboard") or []), row],
        "curves": {**(analytics.get("curves") or {}), strategy_id: curve},
    }
