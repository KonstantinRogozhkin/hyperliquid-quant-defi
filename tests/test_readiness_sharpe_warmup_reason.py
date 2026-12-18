"""Readiness names the gate that actually left Sharpe unavailable.

performance._ratios needs MIN_SHARPE_DAYS calendar days and MIN_SHARPE_DAYS elapsed days. On the
14th calendar day only ~13 days have elapsed (prod, 2026-12-18: four XS books at days_tracked=14,
elapsed_days=13.0), and the old text read "days_tracked(14) < min_required(14)".
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from hl_quant.analytics.readiness import compute_strategy_readiness_and_capacity


def _row(days: int, elapsed: Any, sharpe: float | None = None) -> dict[str, Any]:
    row: dict[str, Any] = {
        "id": "xs_funding_vr_paper",
        "name": "XS Funding VR",
        "equity_usd": 53_000.0,
        "days_tracked": days,
        "sharpe_net": sharpe,
        "max_dd_net_pct": 1.95,
        "share_price_net": 1.067,
    }
    if elapsed is not ...:
        row["elapsed_days"] = elapsed
    return row


@pytest.mark.parametrize(
    ("days", "elapsed", "expected"),
    [
        (2, 1.5, "days_tracked(2) < min_required(14)"),
        (14, 13.0, "elapsed_days(13) < min_required(14)"),
        (14, 13.958, "elapsed_days(13.96) < min_required(14)"),
        (14, ..., "sharpe_unavailable"),
        (14, None, "sharpe_unavailable"),
        (15, 14.2, "sharpe_unavailable"),
    ],
)
def test_sharpe_fallback_reason_names_the_binding_gate(tmp_path: Path, days: int, elapsed: Any, expected: str) -> None:
    readiness, _ = compute_strategy_readiness_and_capacity(tmp_path, _row(days, elapsed))
    sharpe = readiness["axes_explain"]["sharpe"]
    assert sharpe["is_fallback"] is True
    assert sharpe["score"] == 0.0
    assert sharpe["fallback_reason"] == expected
    assert "sharpe_warmup_lt_14d" in readiness["binding_constraints"]


def test_available_sharpe_has_no_fallback_reason(tmp_path: Path) -> None:
    readiness, _ = compute_strategy_readiness_and_capacity(tmp_path, _row(20, 19.5, sharpe=1.2))
    sharpe = readiness["axes_explain"]["sharpe"]
    assert sharpe["is_fallback"] is False
    assert sharpe["fallback_reason"] is None
    assert "sharpe_warmup_lt_14d" not in readiness["binding_constraints"]
