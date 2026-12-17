"""Synthetic forward-trial history: a few days of hourly-ish ticks on child books that move.

Shared by the golden test (and, before the trial became a portfolio cohort, by its recorder). Everything is integer arithmetic on purpose, so the
inputs are the same bytes on Linux CI and macOS.
"""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

from hl_quant.autopilot.risk_budget import DAY_MS
from hl_quant.common.io import write_json_atomic

FIXTURE_DIR = Path(__file__).resolve().parents[1] / "fixtures" / "forward_trial_golden"
# 01:00 UTC of a fixed day; ticks every 3 hours for 4.5 days give 3 completed UTC days per profile.
T0 = 20500 * DAY_MS + 3_600_000
STEP_MS = 3 * 3_600_000
TICKS = 36
MARKET = {
    "closes": {"BTC": [100.0 + i for i in range(75)], "ETH": [50.0 - i / 10 for i in range(75)]},
    "mids": {"BTC": 175.0, "ETH": 42.0},
    "funding": {"BTC": 10.0, "ETH": -5.0},
}


def tick_ms(i: int) -> int:
    return T0 + i * STEP_MS


def market(i: int) -> dict[str, Any]:
    out = deepcopy(MARKET)
    out["mids"] = {"BTC": 175.0 + (i % 5), "ETH": 42.0 - (i % 3)}
    return out


def write_children(root: Path, i: int) -> None:
    """Child books at tick ``i``: equity drifts with a saw-tooth, costs only grow (every held book has them)."""
    saw = (i % 4) - 1
    write_json_atomic(
        root / "hl_cex_dex_paper/state.json",
        {
            "equity_usd": 100000 + 35 * i + 20 * saw,
            "cum_costs_usd": 40 + 3 * i,
            "positions": {"BTC": {"hl_notional_usd": 30000, "cex_notional_usd": 30000, "hl_sign": -1}},
        },
    )
    write_json_atomic(
        root / "hl_stat_arb_paper/state.json",
        {
            "equity_usd": 50000 - 10 * i + 15 * saw,
            "cum_costs_usd": 10 + i,
            "closed_pairs_count": 3 + i,
            "positions": {
                "p": {"coin_a": "BTC", "coin_b": "ETH", "sign_a": 1, "notional_a_usd": 5000, "notional_b_usd": 4000}
            },
        },
    )
    write_json_atomic(
        root / "hl_xs_funding_shock_paper/state.json",
        {
            "equity_usd": 60000 + 25 * i - 30 * saw,
            "cum_costs_usd": 15 + 2 * i,
            "positions": {"ETH": {"signed_notional_usd": -9000}},
        },
    )
    write_json_atomic(
        root / "hl_hip3_paper/state.json",
        {
            "equity_usd": 40000 + 5 * i,
            "cum_costs_usd": 5 + i,
            "positions": {"NVDA": {"short_symbol": "flx:NVDA", "long_symbol": "xyz:NVDA", "leg_notional_usd": 3000}},
        },
    )


def score_inputs() -> list[tuple[list[float], dict[str, float]]]:
    """Daily excess series (USD) with the drawdown and 2x-cost inputs of the trial's evidence rule."""
    wave = [((7 * d) % 11) - 4.0 for d in range(40)]
    return [
        ([3.0 + w for w in wave], {"max_drawdown_pct": 0.2, "stressed_excess": 50.0}),
        ([0.5 + w for w in wave], {"max_drawdown_pct": 0.2, "stressed_excess": 50.0}),
        ([3.0 + w for w in wave], {"max_drawdown_pct": 0.8, "stressed_excess": 50.0}),
        ([3.0 + w for w in wave[:29]], {"max_drawdown_pct": 0.2, "stressed_excess": 50.0}),
        ([-1.0] * 39 + [500.0], {"max_drawdown_pct": 0.2, "stressed_excess": 50.0}),
    ]


def paired_profiles() -> dict[str, dict[str, Any]]:
    """Forty aligned UTC days for every profile, with different daily excess paths."""
    days = 40
    intervals = [[(20500 + d) * DAY_MS + 3_600_000, (20501 + d) * DAY_MS + 3_600_000] for d in range(days)]
    shift = {"A": 0.0, "B": 1.5, "C": -1.0, "D": 3.0, "E": 0.2, "F": 2.0, "N": 4.0}
    return {
        key: {
            "last_ms": intervals[-1][1],
            "coverage": True,
            "daily_intervals": [list(i) for i in intervals],
            "daily_excess_usd": [delta + ((d * (3 + ord(key))) % 13) - 6.0 for d in range(days)],
            "statistics": {"evidence_sufficient": key != "C"},
        }
        for key, delta in shift.items()
    }


__all__ = ["FIXTURE_DIR", "MARKET", "STEP_MS", "T0", "TICKS", "market", "paired_profiles", "score_inputs", "tick_ms", "write_children"]
