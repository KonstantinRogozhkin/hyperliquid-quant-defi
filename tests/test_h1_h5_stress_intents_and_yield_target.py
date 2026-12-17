"""Tests for H1 (Spot-Perp baseline floor carry unblock) and H5 (Stress-Alpha intents + 30% APY decomposition)."""

from __future__ import annotations

from typing import Any

import pytest

from hl_quant import hl_spot_perp_arb as spa


def _liquid_book(mid: float, half_spread_bps: float = 0.8, size_usd: float = 500_000.0) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
    hs = mid * (half_spread_bps / 1e4)
    qty = size_usd / mid
    bids = [(mid - hs * (1.0 + i * 0.5), qty) for i in range(5)]
    asks = [(mid + hs * (1.0 + i * 0.5), qty) for i in range(5)]
    return bids, asks


def _major_market(
    base: str,
    spot_tok: str,
    mid: float,
    *,
    mark_basis_bps: float = 4.5,
    funding_apr_pct: float = 10.95,
    perp_oi_usd: float = 250_000_000.0,
    spot_day_vol_usd: float = 40_000_000.0,
    expected_half_life_hours: float = 60.0,
) -> dict[str, Any]:
    perp_mark = mid * (1.0 + mark_basis_bps / 1e4)
    fund_h = funding_apr_pct / 100.0 / spa.HOURS_PER_YEAR
    return {
        "base_symbol": base,
        "spot_pair": f"@{base}",
        "spot_token": spot_tok,
        "quote_token": "USDC",
        "is_proxy_hedge": False,
        "only_isolated": False,
        "max_leverage": 20,
        "spot_mid_px": mid,
        "perp_mark_px": perp_mark,
        "perp_oracle_px": perp_mark,
        "funding_rate_h": fund_h,
        "spot_day_vol_usd": spot_day_vol_usd,
        "perp_day_vol_usd": 500_000_000.0,
        "perp_oi_usd": perp_oi_usd,
        "expected_half_life_hours": expected_half_life_hours,
    }


def _make_book_fetcher(markets: list[dict[str, Any]], *, thin_symbols: set[str] | None = None) -> Any:
    by_key: dict[str, tuple[list[tuple[float, float]], list[tuple[float, float]]]] = {}
    thin = thin_symbols or set()
    for m in markets:
        base = m["base_symbol"]
        size = 500.0 if base in thin else 500_000.0
        by_key[m["spot_pair"]] = _liquid_book(m["spot_mid_px"], half_spread_bps=0.8, size_usd=size)
        by_key[base] = _liquid_book(m["perp_mark_px"], half_spread_bps=0.8, size_usd=size)

    def _fetch(key: str) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
        return by_key[key]

    return _fetch


# --------------------------------------------------------------------------- H1: Spot-Perp Baseline Floor Carry


def test_h1_baseline_floor_carry_default_off_and_opt_in_unblocks_liquid_majors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("HL_SPOT_PERP_ALLOW_BASELINE_CARRY", raising=False)
    majors = [
        _major_market("BTC", "UBTC", 90_000.0, mark_basis_bps=4.2),
        _major_market("ETH", "UETH", 3_200.0, mark_basis_bps=3.8),
        _major_market("SOL", "USOL", 180.0, mark_basis_bps=5.5),
        _major_market("HYPE", "HYPE", 25.0, mark_basis_bps=3.2),
    ]
    fetcher = _make_book_fetcher(majors)

    # 1. Default config (allow_baseline_floor_carry=False) preserves half_life_ratio<2.5 block
    cfg_default = spa.SpotPerpPaperConfig(
        use_tier_based_leverage=True,
        use_alo_maker_execution=False,
        enforce_half_life_gate=True,
    )
    snap_default = spa.scan_spot_perp_opportunities(
        cfg=cfg_default,
        markets=majors,
        book_fetcher=fetcher,
        hlp_summary=(8.0, 200_000_000.0),
        now_ms=1_765_000_000_000,
    )
    for opp in snap_default.opportunities:
        assert not opp.eligible
        assert "half_life_ratio<2.5" in opp.reject_reason
        assert opp.baseline_floor_carry_override is False
        assert opp.net_deposit_apr_pct == pytest.approx(8.64, abs=0.05)

    # 2. Opt-in via config unblocks all 4 liquid majors at HyperCore's 10.95% baseline floor
    cfg_opt_in = spa.SpotPerpPaperConfig(
        use_tier_based_leverage=True,
        use_alo_maker_execution=False,
        enforce_half_life_gate=True,
        allow_baseline_floor_carry=True,
    )
    snap_opt_in = spa.scan_spot_perp_opportunities(
        cfg=cfg_opt_in,
        markets=majors,
        book_fetcher=fetcher,
        hlp_summary=(8.0, 200_000_000.0),
        now_ms=1_765_000_000_000,
    )
    assert len(snap_opt_in.opportunities) == 4
    for opp in snap_opt_in.opportunities:
        assert opp.eligible is True
        assert opp.reject_reason == ""
        assert opp.baseline_floor_carry_override is True
        assert opp.payback_hours is not None and opp.payback_hours <= 120.0

    # 3. Env var HL_SPOT_PERP_ALLOW_BASELINE_CARRY=true enables override unless explicitly disabled
    monkeypatch.setenv("HL_SPOT_PERP_ALLOW_BASELINE_CARRY", "true")
    snap_env = spa.scan_spot_perp_opportunities(
        cfg=cfg_default,
        markets=majors,
        book_fetcher=fetcher,
        hlp_summary=(8.0, 200_000_000.0),
        now_ms=1_765_000_000_000,
    )
    assert all(o.eligible and o.baseline_floor_carry_override for o in snap_env.opportunities)

    snap_explicit_off = spa.scan_spot_perp_opportunities(
        cfg=cfg_default,
        markets=majors,
        book_fetcher=fetcher,
        hlp_summary=(8.0, 200_000_000.0),
        now_ms=1_765_000_000_000,
        allow_baseline_floor_carry=False,
    )
    assert all((not o.eligible) and (not o.baseline_floor_carry_override) for o in snap_explicit_off.opportunities)


def test_h1_baseline_floor_carry_keeps_liquidity_basis_payback_and_l2_guards_intact(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("HL_SPOT_PERP_ALLOW_BASELINE_CARRY", raising=False)
    markets = [
        _major_market("LOWOI", "ULOWOI", 10.0, perp_oi_usd=20_000_000.0),
        _major_market("LOWVOL", "ULOWVOL", 10.0, spot_day_vol_usd=2_000_000.0),
        _major_market("NEGBASIS", "UNEGBASIS", 100.0, mark_basis_bps=-4.0),
        _major_market("SUBFLOOR", "USUBFLOOR", 100.0, funding_apr_pct=9.2),
        _major_market("THINBOOK", "UTHINBOOK", 100.0),
        _major_market("BTC", "UBTC", 90_000.0, mark_basis_bps=4.0),
    ]
    fetcher = _make_book_fetcher(markets, thin_symbols={"THINBOOK"})
    cfg = spa.SpotPerpPaperConfig(
        use_tier_based_leverage=True,
        use_alo_maker_execution=False,
        enforce_half_life_gate=True,
        allow_baseline_floor_carry=True,
    )
    snap = spa.scan_spot_perp_opportunities(
        cfg=cfg,
        markets=markets,
        book_fetcher=fetcher,
        hlp_summary=(8.0, 200_000_000.0),
        now_ms=1_765_000_000_000,
    )
    by_sym = {o.base_symbol: o for o in snap.opportunities}

    assert by_sym["BTC"].eligible is True
    assert by_sym["BTC"].baseline_floor_carry_override is True

    for blocked in ("LOWOI", "LOWVOL", "NEGBASIS", "SUBFLOOR", "THINBOOK"):
        assert by_sym[blocked].eligible is False, f"{blocked} must remain blocked"
        assert by_sym[blocked].baseline_floor_carry_override is False
        assert "half_life_ratio<2.5" in by_sym[blocked].reject_reason
    assert "thin_l2_book" in by_sym["THINBOOK"].reject_reason

    # High payback (> 120h) must NOT be waived even on liquid BTC
    cfg_high_fee = spa.SpotPerpPaperConfig(
        use_tier_based_leverage=True,
        use_alo_maker_execution=False,
        enforce_half_life_gate=True,
        allow_baseline_floor_carry=True,
        spot_maker_fee_bps=8.0,
        perp_maker_fee_bps=4.5,
    )
    snap_high_pb = spa.scan_spot_perp_opportunities(
        cfg=cfg_high_fee,
        markets=[_major_market("BTC", "UBTC", 90_000.0, mark_basis_bps=1.0)],
        book_fetcher=_make_book_fetcher([_major_market("BTC", "UBTC", 90_000.0, mark_basis_bps=1.0)]),
        hlp_summary=(8.0, 200_000_000.0),
        now_ms=1_765_000_000_000,
    )
    btc_pb = snap_high_pb.opportunities[0]
    assert btc_pb.payback_hours is not None and btc_pb.payback_hours > 120.0
    assert btc_pb.eligible is False
    assert btc_pb.baseline_floor_carry_override is False
    assert "half_life_ratio<2.5" in btc_pb.reject_reason


# --------------------------------------------------------------------------- H5a: Stress-Alpha TargetIntent Feed


# --------------------------------------------------------------------------- H5b: 30% APY Yield Decomposition


