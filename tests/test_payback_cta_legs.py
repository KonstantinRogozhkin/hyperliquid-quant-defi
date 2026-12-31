"""Crisis-CTA legs of the payback report: the fund keeps no P&L per leg.

``fund_positions`` says so with ``null``. ``open_positions`` promises numbers to its clients and keeps its zeros; the
screens show a dash for them (``isCtaDeal`` in ``frontend/src/components/dealKinds.ts``).
"""

from __future__ import annotations

import json
from pathlib import Path

from hl_quant.hl_payback import build_payback_payload

NOW_MS = 1_798_500_000_000
HOUR_MS = 3_600_000


def test_the_pnl_of_a_cta_leg_is_unknown_in_the_positions_of_the_fund(tmp_path: Path) -> None:
    fund = {
        "starting_capital_usd": 250_000.0,
        "net_equity_usd": 250_500.0,
        "gross_equity_usd": 250_500.0,
        "last_tick_ms": NOW_MS,
        "sleeve_allocations_usd": {"crisis_cta": 10_000.0},
        "sleeves": [{"name": "crisis_cta", "allocation_usd": 10_000.0, "actual_weight_pct": 4.0}],
        # Everything the fund knows about a leg: its size, its last price and since when it is open.
        "cta_state": {
            "weights": {"BTC": -0.2, "SOL": 0.1},
            "positions_qty": {"BTC": -0.02, "SOL": 5.0},
            "last_closes": {"BTC": 100_000.0, "SOL": 200.0},
            "leg_opened_ms": {"BTC": NOW_MS - 50 * HOUR_MS, "SOL": NOW_MS - 5 * HOUR_MS},
            "funding_apr_by_coin": {"BTC": 10.0, "SOL": 10.0},
            "gross_leverage": 0.3,
            "cum_pnl_usd": 400.0,
        },
    }
    path = tmp_path / "hl_autopilot" / "state.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(fund), encoding="utf-8")

    payback = build_payback_payload(data_root=tmp_path, overview={"autopilot": fund})

    for listed, pnl in (("open_positions", 0.0), ("fund_positions", None)):
        legs = {row["symbol"]: row for row in payback[listed] if "(CTA)" in row["symbol"]}
        assert set(legs) == {"BTC (CTA)", "SOL (CTA)"}, listed
        for leg in legs.values():
            assert [leg[key] for key in ("earned_carry_usd", "basis_mtm_usd", "net_pnl_usd")] == [pnl] * 3, listed
        # The status speaks of the funding the leg receives or pays, never of a profit nobody measured.
        assert {k: v["status_code"] for k, v in legs.items()} == {"BTC (CTA)": "flat", "SOL (CTA)": "recovering"}
        assert legs["BTC (CTA)"]["carry_per_day_usd"] > 0.0 > legs["SOL (CTA)"]["carry_per_day_usd"]
