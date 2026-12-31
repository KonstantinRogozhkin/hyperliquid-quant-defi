"""Contracts at the boundaries between model, pricing and execution."""

import pytest

from hl_quant.autopilot.config import AutopilotConfig
from hl_quant.autopilot.rebalance_costs import RebalanceCosts
from hl_quant.autopilot.tick_inputs import (
    _ACCELERATED_SLEEVES,
    _ALPHA_SLEEVES,
    _READINESS_SLEEVES,
    _TRADING_SLEEVES,
)


def test_registry_preserves_original_rebalance_order_and_readiness_aliases():
    # A new registry member must not silently change the baskets or summation order.
    alpha = (
        "spot_perp_paper",
        "cross_dex_paper",
        "cex_dex_paper",
        "stat_arb_paper",
        "hip3_paper",
        "boros_paper",
        "micro_alpha_paper",
        "xsec_alpha_paper",
        "xs_funding_shock_paper",
        "xs_session_vol_paper",
        "xs_clv_pressure_paper",
        "xs_funding_vr_paper",
        "promoted_alpha_pool_paper",
        "mm_as_sleeve",
        "metamodel_paper",
    )
    assert _ALPHA_SLEEVES == alpha
    assert _TRADING_SLEEVES == (*alpha, "crisis_cta")
    assert _ACCELERATED_SLEEVES == {
        "cross_dex_paper",
        "stat_arb_paper",
        "micro_alpha_paper",
        "xsec_alpha_paper",
        "xs_funding_shock_paper",
        "xs_session_vol_paper",
        "xs_clv_pressure_paper",
        "xs_funding_vr_paper",
        "promoted_alpha_pool_paper",
    }
    assert _READINESS_SLEEVES == {
        **{key: key for key in alpha[2:-2]},
        "spot_perp": "spot_perp_paper",
        "cross_dex": "cross_dex_paper",
        "metamodel": "metamodel_paper",
    }


def test_netting_only_credits_participating_trades_at_their_traded_notional():
    model = RebalanceCosts(
        AutopilotConfig(
            use_sleeve_maker_rebalance_costs=False, rebalance_cost_bps=10, min_rebalance_cost_deployed_frac=0
        ),
        {"a": {"deployed_frac": 0.5}, "b": {"deployed_frac": 1.0}},
        100_000,
    )
    # a trades 50% of its $20k move at 10 bps = $10; b is not in the crossing. Gross flow offsets 30% of it.
    savings = model.netting_savings(
        naive_cost_usd=30,
        act_w={"a": 0.1, "b": 0.3},
        tgt_w={"a": 0.3, "b": 0.1},
        netting_doc={
            "estimated_fee_savings_usd": 100,
            "gross_flow_notional_usd": 10000,
            "netted_offset_usd": 3000,
            "participating_sleeves": ["a"],
        },
    )
    assert savings == pytest.approx(3.0)


def test_live_dvol_is_fetched_once_and_frozen_for_replays(tmp_path, monkeypatch):
    import httpx

    from hl_quant.autopilot import tick_inputs
    from hl_quant.autopilot.tick import run_autopilot_tick
    from hl_quant.common.io import write_json_atomic

    now = 1_796_000_000_000
    requests = []

    def deribit(request):
        requests.append(request)
        return httpx.Response(
            200,
            json={
                "result": {
                    "data": [
                        [now - 86_400_000, 0, 0, 0, 40.0],
                        [now, 0, 0, 0, 82.5],
                    ]
                }
            },
        )

    monkeypatch.setattr(tick_inputs, "fetch_hypercore_daily_closes_with_dates", lambda *a, **kw: {})
    monkeypatch.setattr(tick_inputs, "fetch_mid_prices", lambda *a, **kw: {})
    monkeypatch.setattr(tick_inputs, "_post_info_with_retry", lambda *a, **kw: None)
    snapshot = {}
    cfg = AutopilotConfig(enable_cta_regime_gate=True, enforce_readiness_caps=False)
    kwargs = dict(data_root=tmp_path, now_ms=now, cfg=cfg, market_snapshot=snapshot)
    with httpx.Client(transport=httpx.MockTransport(deribit)) as client:
        run_autopilot_tick(client, **kwargs)
        assert not client.is_closed
        assert len(requests) == 1
        assert requests[0].url.params["end_timestamp"] == str(now)
        assert snapshot["btc_dvol"] == 82.5
        write_json_atomic(tmp_path / "hl_mm_paper_queue/summary.json", {"btc_dvol": 20.0})
        replay = tick_inputs._load_tick_market(
            client,
            cfg=cfg,
            data_root=tmp_path,
            info_url="",
            daily_closes=None,
            market_snapshot=snapshot,
            obs_utc="",
            ts_ms=now,
            state={},
            risk_policy=None,
            watch_marks={},
            sleeves={},
            btc_dvol=None,
        )
        assert replay.btc_dvol == 82.5
        assert len(requests) == 1


def test_dvol_fallback_prefers_valid_local_levels_and_handles_unavailability(tmp_path):
    import httpx

    from hl_quant.autopilot.tick_inputs import _resolve_tick_dvol
    from hl_quant.common.io import write_json_atomic
    from tests.writer_documents import session_vol_book

    calls = []

    def unavailable(request):
        calls.append(request)
        raise httpx.ReadTimeout("no data")

    now = 1_796_000_000_000
    with httpx.Client(transport=httpx.MockTransport(unavailable)) as client:
        assert _resolve_tick_dvol(tmp_path, client=None, now_ms=now) is None
        assert _resolve_tick_dvol(tmp_path, client=client, now_ms=now) is None
        write_json_atomic(tmp_path / "hl_mm_paper_queue/summary.json", {"btc_dvol": "nan", "observed_at_ms": now})
        session_vol_book(tmp_path, now_ms=now, btc_dvol=65.0)
        assert _resolve_tick_dvol(tmp_path, client=client, now_ms=now + 500) == 65
        assert len(calls) == 2  # Deribit was asked before the book's older level was taken
        write_json_atomic(tmp_path / "hl_mm_paper_queue/summary.json", {"btc_dvol": 70, "observed_at_ms": now + 500})
        assert _resolve_tick_dvol(tmp_path, client=client, now_ms=now + 1000) == 70
        assert len(calls) == 2


def test_dvol_sources_in_order_mm_then_deribit_then_the_xs_book(tmp_path):
    """27 cases: the XS book's level may be hours old, so it stands in only where nobody else answers."""
    from itertools import product

    import httpx

    from hl_quant.autopilot.tick_inputs import _resolve_tick_dvol
    from hl_quant.common.io import write_json_atomic
    from tests.writer_documents import session_vol_book

    now = 1_796_000_000_000
    levels = (None, 60.0, 90.0)
    roots = {level: tmp_path / str(level) for level in levels}
    for level, root in roots.items():
        if level is not None:
            session_vol_book(root, now_ms=now - int(5.9 * 3_600_000), btc_dvol=level)
    for book, mm, deribit in product(levels, repeat=3):
        write_json_atomic(roots[book] / "hl_mm_paper_queue/summary.json", {"btc_dvol": mm, "observed_at_ms": now})
        rows = [] if deribit is None else [[now - 3_600_000, 0, 0, 0, deribit], [now, 0, 0, 0, deribit]]
        answer = httpx.Response(200, json={"result": {"data": rows}})
        with httpx.Client(transport=httpx.MockTransport(lambda _request, answer=answer: answer)) as client:
            case = f"mm={mm} deribit={deribit} book={book}"
            assert _resolve_tick_dvol(roots[book], client=client, now_ms=now) == (mm or deribit or book), case
            assert _resolve_tick_dvol(roots[book], client=None, now_ms=now) == (mm or book), f"offline {case}"


def test_history_orders_and_deduplicates_before_excluding_clamps():
    import pandas as pd

    from hl_quant.autopilot.tick_history import _accepted_ticks, _numeric_column, _ordered_ticks

    frame = pd.DataFrame(
        {
            "ts_ms": ["3000", "1000", "invalid", "2000", "2000", "3000"],
            "equity_usd": [130, "100", 9999, 120, 115, "135"],
            "nav_guard_triggered": [False, None, False, False, True, False],
        },
        index=[9, 9, 1, 2, 5, 8],
    )
    before = frame.copy(deep=True)
    history = _ordered_ticks(frame)
    assert history["ts_ms"].tolist() == ["1000", "2000", "3000"]
    accepted = _accepted_ticks(history)
    assert _numeric_column(accepted, "equity_usd").tolist() == [100, 135]
    pd.testing.assert_frame_equal(before, frame)


def test_undated_legacy_history_keeps_order_and_invalid_cells():
    import pandas as pd

    from hl_quant.autopilot.tick_history import _accepted_ticks, _numeric_column, _ordered_ticks

    frame = pd.DataFrame({"equity_usd": [110, "bad", 105]}, index=[4, 1, 2])
    series = _numeric_column(_accepted_ticks(_ordered_ticks(frame)), "equity_usd")
    assert series.index.tolist() == [4, 1, 2]
    assert pd.isna(series.loc[1])
    assert series.dropna().tolist() == [110, 105]
