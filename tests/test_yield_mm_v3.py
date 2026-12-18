from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest
from typer.testing import CliRunner

import hl_quant.hl_mm_avellaneda_stoikov as mm
from hl_quant.hl_testnet_executor import AssetSpec
from hl_quant.apps.mm_paper import tick as mm_paper_tick_app
from scripts.analytics import run_hl_mm_paper_tick as paper_cli


def _make_book(coin: str = "ETH", mid: float = 2500.0, half_spread_bps: float = 1.0) -> mm.L2BookSnapshot:
    half = mid * half_spread_bps * 1e-4
    best_bid = mid - half
    best_ask = mid + half
    return mm.L2BookSnapshot(
        coin=coin,
        observed_ms=1_700_000_000_000,
        best_bid=best_bid,
        best_ask=best_ask,
        bid_sz1=5.0,
        ask_sz1=5.0,
        imbalance5=0.0,
        mid_px=mid,
        microprice=mid,
        book_spread_bps=2.0 * half_spread_bps,
    )


def test_interpolate_depth_toxicity_carries_forward_positive_over_trailing_zeros() -> None:
    legacy_tox = {"8": 8.88, "12": 0.0, "16": 0.0}
    assert mm.interpolate_depth_toxicity_bps(11.54, legacy_tox) == pytest.approx(8.88)
    assert mm.interpolate_depth_toxicity_bps(12.0, legacy_tox) == pytest.approx(8.88)
    assert mm.interpolate_depth_toxicity_bps(16.0, legacy_tox) == pytest.approx(8.88)
    assert mm.interpolate_depth_toxicity_bps(20.0, legacy_tox) == pytest.approx(8.88)

    leading_zero_tox = {"4": 0.0, "8": 8.88, "12": 0.0}
    assert mm.interpolate_depth_toxicity_bps(6.0, leading_zero_tox) == pytest.approx(4.44)
    assert mm.interpolate_depth_toxicity_bps(10.0, leading_zero_tox) == pytest.approx(8.88)

    assert mm.interpolate_depth_toxicity_bps(10.0, {"4": 0.0, "8": 0.0}) == 0.0


def test_cli_uses_tightened_lead_pull_bps_while_default_preserved(tmp_path: Path) -> None:
    assert mm.ASParams().lead_pull_bps == 2.0

    captured: dict[str, object] = {}

    def _fake_tick(data_root: Path, **kwargs: object) -> dict[str, object]:
        captured["params"] = kwargs.get("params")
        return {"equity_usd": 10000.0, "summaries": {"ETH": {}}}

    runner = CliRunner()
    with (
        patch.object(mm_paper_tick_app, "_fetch_hip3_markets_safe", return_value=[]),
        patch.object(mm_paper_tick_app, "fetch_cex_bbo_mids", return_value={}),
        patch.object(mm_paper_tick_app, "fetch_hip3_lead_reference_mids", return_value={}),
        patch.object(mm_paper_tick_app, "fetch_mm_funding_apr_by_coin", return_value={}),
        patch.object(mm_paper_tick_app, "warm_up_tkan_micro_burst", return_value=0),
        patch.object(paper_cli.mm, "fetch_deribit_btc_dvol", return_value=(None, None)),
        patch.object(paper_cli.time, "sleep", return_value=None),
        patch.object(paper_cli.mm, "run_mm_paper_queue_tick", side_effect=_fake_tick),
    ):
        result = runner.invoke(paper_cli.app, ["--data-root", str(tmp_path), "--coins", "ETH"])
    assert result.exit_code == 0, result.output
    params = captured["params"]
    assert isinstance(params, mm.ASParams)
    assert params.lead_pull_bps == 1.0


def test_strict_liq_cascade_bias_blocks_unconditionally_across_inventory_signs() -> None:
    book = _make_book("ETH", mid=2500.0, half_spread_bps=1.0)
    spec = AssetSpec(coin="ETH", sz_decimals=4, max_leverage=25)

    # Downside liquidation cascade: never buy even when short inventory wants to unwind
    dec_down_short = mm.compute_as_quotes(book, spec, inventory_sz=-0.02, sigma_tau_bps=8.0, liq_cascade_bias=-0.5)
    assert dec_down_short.bid_px is None
    assert dec_down_short.bid_sz == 0.0
    assert dec_down_short.ask_px is not None

    # Upside liquidation cascade: never sell even when long inventory wants to unwind
    dec_up_long = mm.compute_as_quotes(book, spec, inventory_sz=0.02, sigma_tau_bps=8.0, liq_cascade_bias=0.5)
    assert dec_up_long.ask_px is None
    assert dec_up_long.ask_sz == 0.0
    assert dec_up_long.bid_px is not None


def test_directional_lead_lag_asymmetric_widening() -> None:
    book = _make_book("ETH", mid=2500.0, half_spread_bps=0.5)
    spec = AssetSpec(coin="ETH", sz_decimals=4, max_leverage=25)
    # Zero out lead_beta so reservation_px is identical and only half-spread asymmetry is isolated
    params = mm.ASParams(lead_pull_bps=2.0, lead_beta=0.0, min_half_spread_bps=2.0, max_half_spread_bps=30.0)

    base = mm.compute_as_quotes(book, spec, inventory_sz=0.0, sigma_tau_bps=5.0, params=params, lead_impulse_bps=0.0)
    assert base.bid_px is not None and base.ask_px is not None

    # Upward CEX lead >= 0.5 * lead_pull_bps (1.2 >= 1.0): ask widens, bid stays tight
    up = mm.compute_as_quotes(book, spec, inventory_sz=0.0, sigma_tau_bps=5.0, params=params, lead_impulse_bps=1.2)
    assert up.bid_px == base.bid_px
    assert up.ask_px is not None and up.ask_px > base.ask_px

    # Downward CEX lead <= -0.5 * lead_pull_bps (-1.2 <= -1.0): bid widens, ask stays tight
    down = mm.compute_as_quotes(book, spec, inventory_sz=0.0, sigma_tau_bps=5.0, params=params, lead_impulse_bps=-1.2)
    assert down.ask_px == base.ask_px
    assert down.bid_px is not None and down.bid_px < base.bid_px

    # Below 0.5 * lead_pull_bps threshold: no widening
    small = mm.compute_as_quotes(book, spec, inventory_sz=0.0, sigma_tau_bps=5.0, params=params, lead_impulse_bps=0.5)
    assert small.bid_px == base.bid_px
    assert small.ask_px == base.ask_px

    # HIP-3 growth mode disables directional widening
    growth_params = mm.ASParams(
        hip3_growth_mode=True, lead_pull_bps=2.0, lead_beta=0.0, min_half_spread_bps=2.0, max_half_spread_bps=30.0
    )
    g_base = mm.compute_as_quotes(book, spec, inventory_sz=0.0, sigma_tau_bps=5.0, params=growth_params, lead_impulse_bps=0.0)
    g_up = mm.compute_as_quotes(book, spec, inventory_sz=0.0, sigma_tau_bps=5.0, params=growth_params, lead_impulse_bps=1.2)
    assert g_up.bid_px == g_base.bid_px
    assert g_up.ask_px == g_base.ask_px
