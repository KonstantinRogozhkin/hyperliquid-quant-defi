"""Offline tests for HIP-3 canonical cross-builder ticker aliases."""

from __future__ import annotations

from hl_quant.domain.instruments import canonicalize_hip3_base
from hl_quant.hl_hip3_builder_arb import Hip3BuilderMarket, scan_hip3_cross_builder_arb


def _mkt(
    dex: str,
    symbol: str,
    mark_px: float,
    oracle_px: float,
    funding_apr_pct: float,
    day_vol_usd: float = 5_000_000.0,
) -> Hip3BuilderMarket:
    raw_base = symbol.split(":", 1)[-1]
    return Hip3BuilderMarket(
        dex=dex,
        dex_full_name=dex,
        full_symbol=symbol,
        base_symbol=canonicalize_hip3_base(raw_base),
        mark_px=mark_px,
        oracle_px=oracle_px,
        basis_vs_oracle_bps=round((mark_px - oracle_px) / oracle_px * 1e4, 2),
        funding_rate_h=funding_apr_pct / 8760.0 / 100.0,
        funding_apr_pct=funding_apr_pct,
        day_vol_usd=day_vol_usd,
        oi_usd=day_vol_usd,
        only_isolated=False,
        max_leverage=10,
        growth_mode=True,
        est_taker_fee_bps=0.9,
        est_maker_fee_bps=0.3,
    )


def test_canonicalize_hip3_base_maps_known_aliases() -> None:
    assert canonicalize_hip3_base("anth") == "ANT"
    assert canonicalize_hip3_base("ANTH") == "ANT"
    assert canonicalize_hip3_base("XAU") == "GOLD"
    assert canonicalize_hip3_base("XAG") == "SILVER"
    assert canonicalize_hip3_base("US500") == "SP500"
    assert canonicalize_hip3_base("USTECH") == "XYZ100"
    assert canonicalize_hip3_base("NVDA") == "NVDA"


def test_scan_matches_ant_and_para_anth_but_rejects_mismatched_io_unit() -> None:
    markets = [
        _mkt("xyz", "xyz:ANT", 153.70, 153.92, -82.7, day_vol_usd=800_000_000.0),
        _mkt("para", "para:ANTH", 153.63, 153.92, -110.04, day_vol_usd=2_670_000.0),
        _mkt("io", "io:ANTH", 2708.60, 2710.80, -8.49, day_vol_usd=26_050_000.0),
    ]
    opps = scan_hip3_cross_builder_arb(markets, min_leg_vol_usd=200_000.0, min_spread_apr_pct=15.0)
    assert len(opps) == 1
    opp = opps[0]
    assert opp.base_symbol == "ANT"
    assert opp.short_symbol == "xyz:ANT"
    assert opp.long_symbol == "para:ANTH"
    assert opp.spread_apr_pct > 25.0
    assert opp.oracle_divergence_bps == 0.0
