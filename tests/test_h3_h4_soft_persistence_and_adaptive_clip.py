"""Unit tests for Hypothesis #3 (Stepped Soft-Persistence Starter-Clip Entry)
and Hypothesis #4 (Adaptive L2 Clip Sizing for micro_alpha_paper).
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import httpx
import pytest

from hl_quant import cross_dex_scanner as cds
from hl_quant import hl_cex_dex_paper as cxdp
from hl_quant import hl_cross_dex_paper as cdp
from hl_quant import hl_hip3_builder_arb as hip3
from hl_quant import hl_hip3_paper as hp
from hl_quant.hl_liquidation_and_funding_alpha import (
    HourlyFundingMicroRow,
    LiquidationAndFundingAlphaSnapshot,
)
from hl_quant.hl_micro_alpha_paper import (
    MicroAlphaPaperConfig,
    run_micro_alpha_paper_tick,
)


def _cex_quote(
    dex: str,
    coin: str,
    raw: str,
    mark: float,
    apr: float,
    *,
    oracle: float | None = None,
    vol: float = 20_000_000.0,
    oi: float = 50_000_000.0,
) -> cds.DexMarketQuote:
    return cds.DexMarketQuote(
        dex=dex,
        coin=coin,
        raw_symbol=raw,
        mark_px=mark,
        oracle_px=oracle if oracle is not None else mark,
        funding_rate_h=apr / (cds.HOURS_PER_YEAR * 100.0),
        funding_apr_pct=apr,
        day_vol_usd=vol,
        oi_usd=oi,
        spread_bps=1.0,
    )


def _deep_tight_book(mid: float) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
    qty = max(1_000.0, 200_000.0 / max(mid, 1e-6))
    return [(mid * 0.9999, qty)], [(mid * 1.0001, qty)]


def _wide_illiquid_book(mid: float) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
    qty = max(100.0, 50_000.0 / max(mid, 1e-6))
    return [(mid * 0.995, qty)], [(mid * 1.005, qty)]  # 50 bps half-spread


def _hip3_mkt(
    dex: str,
    base: str,
    mark: float,
    apr: float,
    *,
    oracle: float | None = None,
    vol: float = 10_000_000.0,
    only_isolated: bool = False,
    growth_mode: bool = True,
) -> hip3.Hip3BuilderMarket:
    ora = oracle if oracle is not None else mark
    return hip3.Hip3BuilderMarket(
        dex=dex,
        dex_full_name=dex,
        full_symbol=f"{dex}:{base}",
        base_symbol=base,
        mark_px=mark,
        oracle_px=ora,
        basis_vs_oracle_bps=round((mark - ora) / ora * 1e4, 2) if ora > 0 else 0.0,
        funding_rate_h=apr / (hip3.HOURS_PER_YEAR * 100.0),
        funding_apr_pct=apr,
        day_vol_usd=vol,
        oi_usd=5_000_000.0,
        only_isolated=only_isolated,
        max_leverage=10,
        growth_mode=growth_mode,
        deployer_fee_scale=1.0,
        est_taker_fee_bps=0.9 if growth_mode else 4.5,
        est_maker_fee_bps=0.3 if growth_mode else 1.5,
    )


def _make_micro_row(
    coin: str,
    *,
    oi_usd: float = 15_000_000.0,
    funding_hourly_bps: float = 12.0,
    net_capture_5m_bps: float = 10.0,
    net_capture_1m_bps: float = 6.0,
    mark_px: float = 100.0,
    receiver_side: str = "short",
) -> HourlyFundingMicroRow:
    return HourlyFundingMicroRow(
        coin=coin,
        mark_px=mark_px,
        open_interest_usd=oi_usd,
        funding_hourly_bps=funding_hourly_bps,
        funding_apr_pct=funding_hourly_bps * 87.6,
        settlements_measured=12,
        avg_pre_5m_bps=-1.0,
        avg_post_1m_bps=net_capture_1m_bps,
        avg_post_5m_bps=net_capture_5m_bps,
        net_capture_1m_bps=net_capture_1m_bps,
        net_capture_5m_bps=net_capture_5m_bps,
        receiver_side=receiver_side,
    )


# ---------------------------------------------------------------------------
# Hypothesis #3: CEX x DEX Soft-Persistence Starter Clip
# ---------------------------------------------------------------------------


def test_h3_cex_dex_soft_persistence_starter_default_off_and_opt_in_unlock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("HL_ENABLE_SOFT_PERSISTENCE_ENTRY", raising=False)
    t0 = 1_795_700_000_000
    cfg = cxdp.CexDexPaperConfig(
        starting_capital_usd=100_000.0,
        slot_notional_usd=8_000.0,
        entry_apr_pct=22.0,
        min_persistence_ticks=2,
        use_passive_alo=True,
        use_hl_maker_fee=True,
        use_maker_fees=True,
        max_payback_hours=48.0,
    )
    hl_q = {"SOL": _cex_quote("hyperliquid", "SOL", "SOL", 100.0, 62.0)}
    cex_q = {
        "okx": {"SOL": _cex_quote("okx", "SOL", "SOL-USDT-SWAP", 100.0, 2.0)},  # 60% >= 1.25*22% = 27.5%
        "bybit": {},
        "binance": {},
    }

    # 1. Default (unset) keeps strict persistence rejection
    res_default = cxdp.run_cex_dex_paper_tick(
        state_dir=tmp_path / "default_off",
        cfg=cfg,
        now_ms=t0,
        hl_quotes=hl_q,
        cex_quotes_by_venue=cex_q,
        book_fetcher=lambda *args: _deep_tight_book(100.0),
    )
    assert res_default["state"]["positions"] == {}
    assert res_default["state"]["gate_rejections"].get("persistence", 0) >= 1

    # 2. Enabled via kwarg unlocks 35% starter clip ($8,000 * 0.35 = $2,800)
    res_on = cxdp.run_cex_dex_paper_tick(
        state_dir=tmp_path / "opt_in_kwarg",
        cfg=cfg,
        now_ms=t0,
        hl_quotes=hl_q,
        cex_quotes_by_venue=cex_q,
        book_fetcher=lambda *args: _deep_tight_book(100.0),
        enable_soft_persistence_entry=True,
    )
    assert "SOL" in res_on["state"]["positions"]
    pos = res_on["state"]["positions"]["SOL"]
    assert pos["leg_notional_usd"] == pytest.approx(8_000.0 * 0.35)
    assert pos["entry_mode"] == "soft_persistence_starter"
    assert pos["slot_scale"] == pytest.approx(0.35)
    open_trades = [tr for tr in res_on["trades_this_tick"] if tr["action"] == "OPEN"]
    assert len(open_trades) == 1
    assert open_trades[0]["entry_mode"] == "soft_persistence_starter"
    assert open_trades[0]["slot_scale"] == pytest.approx(0.35)

    # 3. Enabled via env var HL_ENABLE_SOFT_PERSISTENCE_ENTRY=true also works
    monkeypatch.setenv("HL_ENABLE_SOFT_PERSISTENCE_ENTRY", "true")
    res_env = cxdp.run_cex_dex_paper_tick(
        state_dir=tmp_path / "opt_in_env",
        cfg=cfg,
        now_ms=t0,
        hl_quotes=hl_q,
        cex_quotes_by_venue=cex_q,
        book_fetcher=lambda *args: _deep_tight_book(100.0),
    )
    assert "SOL" in res_env["state"]["positions"]
    assert res_env["state"]["positions"]["SOL"]["entry_mode"] == "soft_persistence_starter"


def test_h3_cex_dex_soft_persistence_still_rejects_weak_spread_and_safety_guards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("HL_ENABLE_SOFT_PERSISTENCE_ENTRY", raising=False)
    t0 = 1_795_700_000_000
    cfg = cxdp.CexDexPaperConfig(
        starting_capital_usd=100_000.0,
        slot_notional_usd=8_000.0,
        entry_apr_pct=22.0,
        min_persistence_ticks=2,
        use_passive_alo=False,
        use_hl_maker_fee=False,
        entry_mode="taker",
        max_payback_hours=48.0,
        premium_contradiction_bps=25.0,
    )
    hl_q = {
        # Weak spread: 24% >= 22% but < 1.25 * 22% (27.5%) -> rejected
        "WEAK": _cex_quote("hyperliquid", "WEAK", "WEAK", 100.0, 26.0),
        # Strong spread (50%) but HL mark-oracle premium contradicts short HL (-40 bps < -25 bps) -> rejected
        "BADPREM": _cex_quote("hyperliquid", "BADPREM", "BADPREM", 99.6, 52.0, oracle=100.0),
        # Strong spread (50%) but wide illiquid L2 book -> rejected by l2_slippage
        "THIN": _cex_quote("hyperliquid", "THIN", "THIN", 100.0, 52.0),
    }
    cex_q = {
        "okx": {
            "WEAK": _cex_quote("okx", "WEAK", "WEAK-USDT-SWAP", 100.0, 2.0),
            "BADPREM": _cex_quote("okx", "BADPREM", "BADPREM-USDT-SWAP", 99.6, 2.0),
            "THIN": _cex_quote("okx", "THIN", "THIN-USDT-SWAP", 100.0, 2.0),
        },
        "bybit": {},
        "binance": {},
    }

    def fake_book(venue: str, sym: str, *_extra):
        if "THIN" in sym:
            return _wide_illiquid_book(100.0)
        if "BADPREM" in sym:
            return _deep_tight_book(99.6)
        return _deep_tight_book(100.0)

    res = cxdp.run_cex_dex_paper_tick(
        state_dir=tmp_path,
        cfg=cfg,
        now_ms=t0,
        hl_quotes=hl_q,
        cex_quotes_by_venue=cex_q,
        book_fetcher=fake_book,
        enable_soft_persistence_entry=True,
    )
    assert res["state"]["positions"] == {}
    rej = res["state"]["gate_rejections"]
    assert rej.get("persistence", 0) >= 1
    assert rej.get("l2_slippage", 0) >= 1


# ---------------------------------------------------------------------------
# Hypothesis #3: Cross-DEX Soft-Persistence Starter Clip
# ---------------------------------------------------------------------------


def test_h3_cross_dex_soft_persistence_starter_behavior_and_guards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("HL_ENABLE_SOFT_PERSISTENCE_ENTRY", raising=False)
    t0 = 1_795_700_000_000
    cfg = cdp.CrossDexPaperConfig(
        starting_capital_usd=50_000.0,
        slot_notional_usd=5_000.0,
        entry_apr_pct=22.0,
        min_persistence_ticks=2,
        enable_basis_carry_combo=False,
        use_passive_alo=False,
        use_hl_maker_fee=False,
        entry_mode="taker",
        max_breakeven_hours=48.0,
        blacklisted_pairs=("TOXIC",),
    )
    hl_q = {
        "ETH": _cex_quote("hyperliquid", "ETH", "ETH", 2000.0, 72.0),
        "WEAK": _cex_quote("hyperliquid", "WEAK", "WEAK", 100.0, 25.0),
        "TOXIC": _cex_quote("hyperliquid", "TOXIC", "TOXIC", 100.0, 80.0),
        "THIN": _cex_quote("hyperliquid", "THIN", "THIN", 100.0, 75.0),
    }
    lt_q = {
        "ETH": _cex_quote("lighter", "ETH", "ETH", 2000.0, 0.0),
        "WEAK": _cex_quote("lighter", "WEAK", "WEAK", 100.0, 0.0),
        "TOXIC": _cex_quote("lighter", "TOXIC", "TOXIC", 100.0, 0.0),
        "THIN": _cex_quote("lighter", "THIN", "THIN", 100.0, 0.0),
    }

    def fake_book(dex: str, sym: str):
        if sym == "ETH":
            return _deep_tight_book(2000.0)
        if sym == "THIN":
            return _wide_illiquid_book(100.0)
        return _deep_tight_book(100.0)

    with httpx.Client() as client:
        # Default False -> ETH blocked by persistence
        res_off = cdp.run_cross_dex_paper_tick(
            client,
            state_dir=tmp_path / "off",
            cfg=cfg,
            now_ms=t0,
            hl_quotes=hl_q,
            lighter_quotes=lt_q,
            book_fetcher=fake_book,
        )
        assert res_off["state"]["positions"] == {}
        assert res_off["gated_stats"]["skipped_persistence"] >= 1

        # Enabled -> ONLY ETH opens at 35% starter clip ($1,750); WEAK, TOXIC, THIN stay rejected
        res_on = cdp.run_cross_dex_paper_tick(
            client,
            state_dir=tmp_path / "on",
            cfg=cfg,
            now_ms=t0,
            hl_quotes=hl_q,
            lighter_quotes=lt_q,
            book_fetcher=fake_book,
            enable_soft_persistence_entry=True,
        )
        assert list(res_on["state"]["positions"].keys()) == ["ETH"]
        pos = res_on["state"]["positions"]["ETH"]
        assert pos["leg_notional_usd"] == pytest.approx(5_000.0 * 0.35)
        assert pos["entry_mode"] == "soft_persistence_starter"
        assert pos["slot_scale"] == pytest.approx(0.35)
        open_tr = [tr for tr in res_on["trades"] if tr["action"] == "OPEN"]
        assert len(open_tr) == 1
        assert open_tr[0]["entry_mode"] == "soft_persistence_starter"
        assert open_tr[0]["slot_scale"] == pytest.approx(0.35)
        assert res_on["gated_stats"]["skipped_persistence"] >= 1  # WEAK
        assert res_on["gated_stats"]["skipped_l2_slip"] >= 1  # THIN


# ---------------------------------------------------------------------------
# Hypothesis #3: HIP-3 Soft-Persistence Starter Clip & Hard Guard Preservation
# ---------------------------------------------------------------------------


def test_h3_hip3_soft_persistence_starter_preserves_oracle_off_hours_and_isolated_guards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("HL_ENABLE_SOFT_PERSISTENCE_ENTRY", raising=False)
    # Wednesday 2026-12-02 16:00 UTC (11:00 ET regular US cash session)
    t_regular = int(datetime(2026, 12, 2, 16, 0, tzinfo=timezone.utc).timestamp() * 1000)
    # Saturday 2026-12-05 16:00 UTC (US_WEEKEND off-hours)
    t_weekend = int(datetime(2026, 12, 5, 16, 0, tzinfo=timezone.utc).timestamp() * 1000)

    cfg = hp.Hip3PaperConfig(
        starting_capital_usd=50_000.0,
        slot_notional_usd=5_000.0,
        isolated_slot_scale=0.5,
        per_leg_leverage=2.0,
        min_clean_streak=2,
        entry_apr_pct=20.0,
        max_oracle_div_bps=15.0,
        use_taker_fees=True,
        use_passive_alo=False,
        max_payback_hours=48.0,
        block_off_hours_entries=True,
    )
    mkts = [
        # Strong Cross NVDA: 35% >= 1.25 * 20% (25%) -> eligible for 35% starter clip ($1,750)
        _hip3_mkt("io", "NVDA", 150.0, 40.0, only_isolated=False),
        _hip3_mkt("xyz", "NVDA", 150.0, 5.0, only_isolated=False),
        # Strong onlyIsolated TSLA: 40% -> preserves 0.5x isolated scaling * 0.35x starter = $875
        _hip3_mkt("io", "TSLA", 200.0, 45.0, only_isolated=True),
        _hip3_mkt("xyz", "TSLA", 200.0, 5.0, only_isolated=True),
        # Weak AAPL: 22% >= 20% but < 25% -> MUST stay rejected by persistence
        _hip3_mkt("io", "AAPL", 180.0, 27.0, only_isolated=False),
        _hip3_mkt("xyz", "AAPL", 180.0, 5.0, only_isolated=False),
        # High oracle divergence MSFT: 25 bps > 15 bps -> MUST stay rejected by oracle_div
        _hip3_mkt("io", "MSFT", 400.0, 55.0, oracle=401.0, only_isolated=False),
        _hip3_mkt("xyz", "MSFT", 400.0, 5.0, oracle=400.0, only_isolated=False),
    ]

    def fake_book(sym: str):
        for base, px in (("NVDA", 150.0), ("TSLA", 200.0), ("AAPL", 180.0), ("MSFT", 400.0)):
            if base in sym:
                return _deep_tight_book(px)
        return _deep_tight_book(100.0)

    # 1. Default False blocks all tick-1 candidates via persistence
    r_off = hp.run_hip3_paper_tick(
        state_dir=tmp_path / "hip3_off",
        cfg=cfg,
        now_ms=t_regular,
        markets=mkts,
        book_fetcher=fake_book,
    )
    assert r_off["state"]["positions"] == {}
    assert r_off["gated_stats"]["skipped_streak"] >= 2

    # 2. Enabled during regular hours unlocks NVDA (35% = $1,750) and TSLA (0.5 * 0.35 = $875),
    #    while still rejecting AAPL (weak spread) and MSFT (oracle divergence > 15 bps).
    r_on = hp.run_hip3_paper_tick(
        state_dir=tmp_path / "hip3_on",
        cfg=cfg,
        now_ms=t_regular,
        markets=mkts,
        book_fetcher=fake_book,
        enable_soft_persistence_entry=True,
    )
    assert set(r_on["state"]["positions"].keys()) == {"NVDA", "TSLA"}
    nvda = r_on["state"]["positions"]["NVDA"]
    assert nvda["leg_notional_usd"] == pytest.approx(5_000.0 * 0.35)
    assert nvda["margin_locked_usd"] == pytest.approx(5_000.0 * 0.35)  # 2 * N / 2.0 independent DEX margin
    assert nvda["entry_mode"] == "soft_persistence_starter"
    assert nvda["slot_scale"] == pytest.approx(0.35)

    tsla = r_on["state"]["positions"]["TSLA"]
    assert tsla["leg_notional_usd"] == pytest.approx(5_000.0 * 0.5 * 0.35)
    assert tsla["margin_locked_usd"] == pytest.approx(5_000.0 * 0.5 * 0.35)
    assert tsla["entry_mode"] == "soft_persistence_starter"
    assert tsla["slot_scale"] == pytest.approx(0.5 * 0.35)
    assert r_on["gated_stats"]["skipped_oracle"] >= 1
    assert r_on["gated_stats"]["skipped_streak"] >= 1

    # 3. Off-hours (US_WEEKEND) MUST STILL be blocked even with enable_soft_persistence_entry=True
    r_wknd = hp.run_hip3_paper_tick(
        state_dir=tmp_path / "hip3_wknd",
        cfg=cfg,
        now_ms=t_weekend,
        markets=mkts[:2],  # Strong NVDA only
        book_fetcher=fake_book,
        enable_soft_persistence_entry=True,
    )
    assert r_wknd["state"]["positions"] == {}
    assert r_wknd["state"]["gate_rejections"].get("timing_gate", 0) >= 1
    assert any(
        ev.get("reason_raw") == "off_hours"
        for ev in r_wknd["state"]["recent_gate_rejections"]
    )


# ---------------------------------------------------------------------------
# Hypothesis #4: micro_alpha_paper Adaptive L2 Clip Sizing
# ---------------------------------------------------------------------------


def test_h4_micro_alpha_adaptive_l2_clip_resizes_exact_book_and_respects_default_off(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("HL_MICRO_ALPHA_ADAPTIVE_L2_CLIP", raising=False)
    t0 = 1_700_000_000_000
    snap = LiquidationAndFundingAlphaSnapshot(
        observed_at_ms=t0,
        whales_scanned=10,
        whales_with_positions=5,
        liq_positions_count=5,
        clusters=[],
        funding_micro=[
            _make_micro_row("SOL", oi_usd=20_000_000.0, funding_hourly_bps=12.0, net_capture_5m_bps=10.0, mark_px=100.0),
        ],
    )
    # Book mid = 100.0:
    # Top bid level has $1,500 depth at 99.98 (2.0 bps slip vs mid)
    # Second bid level has $10,000 depth at 99.85 (15.0 bps slip vs mid)
    # -> Full $4,000 short clip walks into level 2: VWAP slip ≈ 10.1 bps > 5.0 bps (FAILS!)
    # -> Adaptive clip downsizes to ~$1,950 (scale ≈ 0.49) where VWAP slip <= 5.0 bps (PASSES!)
    stepped_book = (
        [(99.98, 15.0), (99.85, 100.0)],
        [(100.02, 50.0)],
    )
    cfg = MicroAlphaPaperConfig(
        settlement_slot_notional_usd=4_000.0,
        enable_oi_scaled_clip_gate=True,
        settlement_oi_scaled_max_slippage_bps=5.0,
        settlement_max_clip_oi_share=0.01,
    )

    # 1. Default False rejects full clip on l2_slippage
    res_off = run_micro_alpha_paper_tick(
        state_dir=tmp_path / "off",
        cfg=cfg,
        now_ms=t0,
        snapshot=snap,
        live_l2_books={"SOL": stepped_book},
    )
    assert res_off["state"]["settlement_positions"] == {}
    assert res_off["state"]["gate_rejections"].get("l2_slippage", 0) == 1

    # 2. Opt-in adaptive L2 clip finds largest executable clip <= 5.0 bps
    res_on = run_micro_alpha_paper_tick(
        state_dir=tmp_path / "on",
        cfg=cfg,
        now_ms=t0,
        snapshot=snap,
        live_l2_books={"SOL": stepped_book},
        enable_adaptive_l2_clip=True,
    )
    assert "SOL" in res_on["state"]["settlement_positions"]
    spos = res_on["state"]["settlement_positions"]["SOL"]
    assert spos["adaptive_l2_resized"] is True
    assert 0.25 <= spos["adaptive_clip_scale"] < 1.0
    assert 1_000.0 <= spos["notional_usd"] < 4_000.0
    assert spos["entry_l2_slip_bps"] <= 5.0 + 1e-6

    open_tr = [tr for tr in res_on["trades"] if tr["action"] == "SETTLEMENT_OPEN"]
    assert len(open_tr) == 1
    assert open_tr[0]["adaptive_l2_resized"] is True
    assert open_tr[0]["adaptive_clip_scale"] == pytest.approx(spos["adaptive_clip_scale"])
    assert open_tr[0]["notional_usd"] == pytest.approx(spos["notional_usd"])


def test_h4_micro_alpha_adaptive_l2_clip_env_toggle_and_illiquid_rejection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HL_MICRO_ALPHA_ADAPTIVE_L2_CLIP", "true")
    t0 = 1_700_000_000_000
    snap = LiquidationAndFundingAlphaSnapshot(
        observed_at_ms=t0,
        whales_scanned=10,
        whales_with_positions=5,
        liq_positions_count=5,
        clusters=[],
        funding_micro=[
            # Resizable via scalar impact spread (8.0 bps > 5.0 bps cap, shrinks to <= 5.0 bps above min clip)
            _make_micro_row("ETH", oi_usd=30_000_000.0, funding_hourly_bps=12.0, net_capture_5m_bps=10.0, mark_px=2000.0),
            # Completely illiquid book (wide 20 bps half-spread even for $100 clip) -> MUST reject
            _make_micro_row("DEADBOOK", oi_usd=20_000_000.0, funding_hourly_bps=15.0, net_capture_5m_bps=12.0, mark_px=10.0),
            # Completely illiquid scalar impact spread (25.0 bps -> even at 0.25x is 11.7 bps > 5.0) -> MUST reject
            _make_micro_row("DEADSCALAR", oi_usd=20_000_000.0, funding_hourly_bps=15.0, net_capture_5m_bps=12.0, mark_px=10.0),
            # Negative net EV after RT fees (funding 2.0 bps <= 3.0 bps RT maker fees) -> MUST reject
            _make_micro_row("NEGEV", oi_usd=20_000_000.0, funding_hourly_bps=2.0, net_capture_5m_bps=6.0, mark_px=10.0),
        ],
    )
    dead_book = (
        [(9.98, 500.0)],   # 20 bps half-spread vs mid 10.00
        [(10.02, 500.0)],
    )
    cfg = MicroAlphaPaperConfig(
        settlement_slot_notional_usd=4_000.0,
        enable_oi_scaled_clip_gate=True,
        settlement_oi_scaled_max_slippage_bps=5.0,
        settlement_max_clip_oi_share=0.01,
    )
    res = run_micro_alpha_paper_tick(
        state_dir=tmp_path,
        cfg=cfg,
        now_ms=t0,
        snapshot=snap,
        live_bbo_spread_bps={"ETH": 8.0, "DEADSCALAR": 25.0, "NEGEV": 8.0},
        live_l2_books={"DEADBOOK": dead_book},
    )
    assert list(res["state"]["settlement_positions"].keys()) == ["ETH"]
    eth_pos = res["state"]["settlement_positions"]["ETH"]
    assert eth_pos["adaptive_l2_resized"] is True
    assert 0.25 <= eth_pos["adaptive_clip_scale"] < 1.0
    assert eth_pos["entry_l2_slip_bps"] <= 5.0 + 1e-6
    assert res["state"]["gate_rejections"].get("l2_slippage", 0) == 3
