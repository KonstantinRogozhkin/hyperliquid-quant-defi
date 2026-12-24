"""CEX legs pay the venue's own base-tier tariff, in the production CLI as well as in the model."""

from __future__ import annotations

from datetime import datetime, timezone
import inspect
from pathlib import Path
from typing import Any

import pytest

from hl_quant import cross_dex_scanner as cds
from hl_quant import hl_cex_dex_paper as cdp
from hl_quant.apps.cex_dex_basis import CexDexBasisConfig, run_cex_dex_basis_paper_tick
from scripts.analytics import run_hl_cex_dex_paper_tick as cli

MAKER = {"binance": 2.0, "bybit": 2.0, "okx": 2.0, "gate": 2.0, "bitget": 2.0, "kraken_futures": 2.0, "phemex": 1.0}
TAKER = {"binance": 5.0, "bybit": 5.5, "okx": 5.0, "gate": 5.0, "bitget": 6.0, "kraken_futures": 5.0, "phemex": 6.0}


def test_production_cli_charges_the_model_tariff() -> None:
    """The CLI used to override the tariff with 0.10 bps, a number no venue gives a base-tier account."""
    default = inspect.signature(cli.main).parameters["cex_maker_fee_bps"].default.default
    assert default == cdp.CexDexPaperConfig().cex_maker_fee_bps == pytest.approx(2.0)


@pytest.mark.parametrize("venue", sorted(MAKER))
def test_each_venue_has_its_own_tariff(venue: str) -> None:
    cfg = cdp.CexDexPaperConfig()
    assert cfg.cex_maker_fee_bps_for(venue) == pytest.approx(MAKER[venue])
    assert cfg.cex_taker_fee_bps_for(venue) == pytest.approx(TAKER[venue])


@pytest.mark.parametrize(("venue", "fee"), [("okx", 2.0), ("mexc", 0.0), ("phemex", 1.0)])
def test_passive_quotes_use_the_tariff_of_the_venue(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, venue: str, fee: float
) -> None:
    seen: list[float] = []
    original = cdp.mm.compute_passive_execution_quote

    def _spy(*args: Any, **kwargs: Any) -> Any:
        seen.append(float(kwargs["maker_fee_bps"]))
        return original(*args, **kwargs)

    monkeypatch.setattr(cdp.mm, "compute_passive_execution_quote", _spy)

    def _quote(dex: str, raw: str, apr: float) -> cds.DexMarketQuote:
        return cds.DexMarketQuote(
            dex=dex, coin="ETH", raw_symbol=raw, mark_px=100.0, oracle_px=100.0,
            funding_rate_h=apr / (cds.HOURS_PER_YEAR * 100.0), funding_apr_pct=apr,
            day_vol_usd=50_000_000.0, oi_usd=50_000_000.0, spread_bps=1.0,
        )

    book = ([(99.995, 5_000.0)], [(100.005, 5_000.0)])
    run = cdp.run_cex_dex_paper_tick(
        None,
        state_dir=tmp_path,
        cfg=cdp.CexDexPaperConfig(
            use_maker_fees=True, enabled_cex_venues=(venue,), entry_apr_pct=10.0, min_persistence_ticks=1,
            require_7d_hl_funding_stability=False, use_ewma_entry_gate=False, max_single_cex_venue_share=1.0, max_mexc_venue_share=1.0,
            max_phemex_venue_share=1.0, hl_maker_fee_bps=1.5,
        ),
        now_ms=1_796_600_000_000,
        hl_quotes={"ETH": _quote("hyperliquid", "ETH", 90.0)},
        cex_quotes_by_venue={venue: {"ETH": _quote(venue, "ETH", 0.0)}},
        usdt_usdc_fx=1.0,
        book_fetcher=lambda *_: book,
    )
    assert "ETH" in run["state"]["positions"], run["state"].get("recent_gate_rejections")
    assert set(seen) == {1.5, fee}


def _basis_tick(state_dir: Path, basis_bps: float, cfg: CexDexBasisConfig, *, hour: int = 0) -> dict[str, Any]:
    t0 = int(datetime(2026, 12, 18, 12, tzinfo=timezone.utc).timestamp() * 1000)
    side = {"funding_apr_pct": 5.0, "day_vol_usd": 500e6, "oi_usd": 300e6}
    return run_cex_dex_basis_paper_tick(
        None,
        state_dir=state_dir,
        cfg=cfg,
        now_ms=t0 + hour * 3_600_000,
        hl_quotes={"ETH": {**side, "mark_px": 3000.0 * (1.0 + basis_bps / 1e4)}},
        cex_quotes={"bybit": {"ETH": {**side, "mark_px": 3000.0}}, "okx": {"ETH": {**side, "mark_px": 3000.0}}},
    )["state"]


def test_basis_pair_pays_maker_plus_taker_and_needs_a_basis_that_covers_it(tmp_path: Path) -> None:
    cfg = CexDexBasisConfig(min_persist_ticks=1, min_aligned_funding_apr_pct=0.0, enabled_venues=("bybit", "okx"))
    assert cfg.round_trip_cost_bps("bybit") == pytest.approx(2 * (1.5 + 5.5) + 2.0)
    assert cfg.round_trip_cost_bps("okx") == pytest.approx(2 * (1.5 + 5.0) + 2.0)
    assert CexDexBasisConfig(round_trip_fee_bps=5.0).round_trip_cost_bps("okx") == pytest.approx(7.0)

    # 17 bps clears the 15 bps entry threshold, but 17 - 4 (exit) is less than the 15-16 bps the pair costs.
    thin = _basis_tick(tmp_path / "thin", 17.0, cfg)
    assert thin["positions"] == [] and thin["basis_snapshot"]["cost_rejected"] == 2

    opened = _basis_tick(tmp_path / "wide", 30.0, cfg)
    (pair,) = opened["positions"]
    one_way = cfg.slot_notional_usd * cfg.round_trip_cost_bps(pair["cex_venue"]) / 2 / 1e4
    assert opened["cum_costs_usd"] == pytest.approx(one_way, abs=0.01)
    closed = _basis_tick(tmp_path / "wide", 1.0, cfg, hour=1)
    assert closed["positions"] == [] and closed["cum_costs_usd"] == pytest.approx(2 * one_way, abs=0.01)
