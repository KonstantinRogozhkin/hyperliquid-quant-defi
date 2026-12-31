from __future__ import annotations

import json
from pathlib import Path

import pytest

from hl_quant import hl_tear_sheet as ts
from hl_quant import paper_tracker as pt


def test_alo_fill_rate_throttle_scales_down_xs_rev_below_85_pct():
    sleeves = pt.default_frozen_metamodel()
    # Above 85% -> untouched
    s_ok = pt.apply_alo_fill_rate_throttle(sleeves, 92.0)
    assert [s.weight for s in s_ok] == [s.weight for s in sleeves]

    # At 77.5% (halfway between 85% and 70%) -> xs_rev/xs_mom scaled by 0.5, carry stays at 0.40 (throttled share in cash)
    s_mid = pt.apply_alo_fill_rate_throttle(sleeves, 77.5)
    by_name_mid = {s.spec.name: s.weight for s in s_mid}
    assert by_name_mid["carry_best_cex_L168_in5"] == pytest.approx(0.400, abs=1e-4)
    assert sum(by_name_mid.values()) == pytest.approx(0.700, abs=1e-4)

    # At 65% (<= 70% halt) -> high-turnover price reversal sleeves fully throttled out; carry stays 0.40 (60% cash)!
    s_low = pt.apply_alo_fill_rate_throttle(sleeves, 65.0)
    assert len(s_low) == 1
    assert s_low[0].spec.name == "carry_best_cex_L168_in5"
    assert s_low[0].weight == pytest.approx(0.400)

    # If all sleeves are high-turnover reversal and fill rate <= 70%, returns [] (flat), never 100% unthrottled!
    rev_only = [s for s in sleeves if s.spec.family == "hl_xs_price_reversal_mom"]
    assert pt.apply_alo_fill_rate_throttle(rev_only, 65.0) == []


def test_tear_sheet_collection_and_rendering(tmp_path: Path):
    (tmp_path / "hl_testnet_attribution").mkdir(parents=True)
    (tmp_path / "hl_testnet_attribution" / "attribution.json").write_text(
        json.dumps(
            {
                "equity_usd": 998.82,
                "total_fills": 30,
                "total_volume_usd": 490.86,
                "maker_volume_share_pct": 100.0,
                "effective_fee_bps": 1.5,
                "real_alo_fill_rate_pct": 92.3,
                "audit_orders_filled": 12,
                "audit_orders_placed": 13,
                "vw_markout_bps": -0.7,
                "liq_warnings": [],
            }
        )
    )
    data = ts.collect_tear_sheet_data(tmp_path)
    assert data["latency_bench"]["p50_us"] > 0
    md = ts.format_tear_sheet_markdown(data)
    rich = ts.format_tear_sheet_telegram_rich_html(data)
    assert "Executive Trading Tear-Sheet" in md
    assert "92.3%" in md
    assert '<table bordered striped>' in rich


def test_a_benchmark_measured_on_a_frozen_clock_does_not_leave_the_golden_harness(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The golden tests share a process with this file; a cached p50 of 0 failed whichever test asked next."""
    from tests.invariants.carry_golden import FrozenEnv

    monkeypatch.setattr(ts, "_latency_cache", None)
    with FrozenEnv(1_797_000_000_000, {}):
        assert ts._cached_latency_bench()["p50_us"] == 0.0
    assert ts._cached_latency_bench()["p50_us"] > 0
