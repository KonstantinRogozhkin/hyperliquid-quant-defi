"""Comprehensive M2 regression & feature tests for Boros (F5), HIP-3 (F6), and Carry Sleeves (F4, F7, F8, F9, F11)."""

from __future__ import annotations

from dataclasses import replace
import importlib
import json
from pathlib import Path
import re
import sys
from unittest.mock import patch

import httpx
import numpy as np
import pytest
from typer.testing import CliRunner

from hl_quant import cross_dex_scanner as cds
from hl_quant import hl_boros_paper as bp
from hl_quant import hl_cex_dex_paper as cxdp
from hl_quant import hl_cross_dex_paper as crdp
from hl_quant import hl_hip3_builder_arb as hip3
from hl_quant import hl_hip3_paper as hp
from hl_quant.hl_boros_fixed_funding import BorosActiveMarket, BorosScannerSnapshot
from hl_quant.hl_telemetry_diagnostics import normalize_exit_reason

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts" / "analytics"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))


def _load_cli_app(module_name: str):
    mod = importlib.import_module(module_name)
    return mod.app


def _make_boros_mkt(
    *,
    market_id: int = 1,
    symbol: str = "HL-BTC",
    underlying: str = "BTC",
    days_to_maturity: float = 28.0,
    best_bid: float | None = 28.0,
    best_ask: float | None = 29.0,
    floating: float = 10.0,
    mark: float = 28.0,
    is_actionable: bool = True,
) -> BorosActiveMarket:
    return BorosActiveMarket(
        market_id=market_id,
        name=f"Hyperliquid {underlying}",
        symbol=symbol,
        underlying=underlying,
        is_spread_market=False,
        is_hyperliquid=True,
        maturity_ts=1_800_000_000,
        days_to_maturity=days_to_maturity,
        mark_apr_pct=mark,
        mid_apr_pct=mark,
        best_bid_apr_pct=best_bid,
        best_ask_apr_pct=best_ask,
        floating_apr_pct=floating,
        boros_bid_ask_apr_pct=(best_ask - best_bid) if (best_bid is not None and best_ask is not None) else None,
        maturity_spread_cost_bps=None,
        fixed_minus_float_bid_pct=(best_bid - floating) if best_bid is not None else None,
        float_minus_fixed_ask_pct=(floating - best_ask) if best_ask is not None else None,
        notional_oi=500_000.0,
        volume_24h=100_000.0,
        recommended_action="test",
        is_actionable=is_actionable,
        collateral_symbol="USDT0",
    )


def _hip3_mkt(
    dex: str,
    base: str,
    mark: float,
    apr: float,
    *,
    oracle: float | None = None,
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
        day_vol_usd=10_000_000.0,
        oi_usd=5_000_000.0,
        only_isolated=False,
        max_leverage=10,
        growth_mode=growth_mode,
        deployer_fee_scale=1.0,
        est_taker_fee_bps=0.9 if growth_mode else 4.5,
        est_maker_fee_bps=0.3 if growth_mode else 1.5,
    )


def _dex_q(dex: str, coin: str, raw: str, mark: float, apr: float) -> cds.DexMarketQuote:
    return cds.DexMarketQuote(
        dex=dex,
        coin=coin,
        raw_symbol=raw,
        mark_px=mark,
        funding_rate_h=apr / (cds.HOURS_PER_YEAR * 100.0),
        funding_apr_pct=apr,
        day_vol_usd=20_000_000.0,
        oi_usd=10_000_000.0,
        spread_bps=1.0,
    )


def _book(mid: float, spread_bps: float = 2.0) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
    half = mid * (spread_bps * 0.5 / 1e4)
    qty = max(1_000.0, 200_000.0 / max(mid, 1e-6))
    return [(mid - half, qty)], [(mid + half, qty)]


# --------------------------------------------------------------------------- F5: Boros


def test_f5_boros_ttm_breakeven_spread_gates_and_hold_to_maturity(tmp_path: Path) -> None:
    t0 = 1_796_000_000_000
    snap = BorosScannerSnapshot(
        observed_at_ms=t0,
        total_markets_scanned=4,
        active_markets_count=4,
        hl_and_spread_count=4,
        markets=[
            # 1) Spread |13.5 - 10.0| = 3.5% < 4.0% (even though > ~2.85% hurdle at 28d) -> REJECTED
            _make_boros_mkt(market_id=1, symbol="HL-SMALL", underlying="ETH", days_to_maturity=28.0, best_bid=13.5, best_ask=14.5, floating=10.0),
            # 2) TTM=14d, max BE = 3.5d. Edge = 15% -> BE = 0.19 / 15 * 365 = 4.62d > 3.5d -> REJECTED
            _make_boros_mkt(market_id=2, symbol="HL-SLOWBE", underlying="SOL", days_to_maturity=14.0, best_bid=25.0, best_ask=26.0, floating=10.0),
            # 3) TTM=14d, edge = 25% -> BE = 0.19 / 25 * 365 = 2.774d <= 3.5d AND |diff|=25 >= 4.0 -> ACCEPTED
            _make_boros_mkt(market_id=3, symbol="HL-GOOD", underlying="HYPE", days_to_maturity=14.0, best_bid=35.0, best_ask=36.0, floating=10.0, mark=35.0),
        ],
    )
    d = tmp_path / "boros_hold"
    r0 = bp.run_boros_paper_tick(state_dir=d, now_ms=t0, snapshot=snap)
    assert list(r0["state"]["positions"].keys()) == ["3"]
    pos = r0["state"]["positions"]["3"]
    assert pos["breakeven_days"] <= 0.25 * 14.0
    assert pos["spread_abs_apr_pct"] == pytest.approx(25.0)

    # Under hold_to_maturity=True: near-maturity (0.5d) AND adverse floating (-15% edge) do NOT trigger early exit!
    t1 = t0 + 4 * 3_600_000
    snap_near = {
        "observed_at_ms": t1,
        "markets": [
            _make_boros_mkt(market_id=3, symbol="HL-GOOD", underlying="HYPE", days_to_maturity=0.5, best_bid=35.0, best_ask=36.0, floating=50.0, mark=40.0).to_dict()
        ],
    }
    r1 = bp.run_boros_paper_tick(state_dir=d, now_ms=t1, snapshot=snap_near)
    assert "3" in r1["state"]["positions"]

    # After >= 12h more with market expired (omitted by parse_boros_market when TTM <= 0), rem_days decays to 0.0
    # and settles cleanly as maturity_settlement with 0.0 exit cost BEFORE missing_ticks check!
    t2 = t1 + 13 * 3_600_000
    r2 = bp.run_boros_paper_tick(state_dir=d, now_ms=t2, snapshot={"observed_at_ms": t2, "markets": []})
    assert r2["state"]["positions"] == {}
    assert r2["trades"][-1]["action"] == "CLOSE"
    assert r2["trades"][-1]["reason"] == "maturity_settlement"
    assert r2["trades"][-1]["cost_usd"] == 0.0


def test_f5_boros_wide_hysteresis_when_hold_to_maturity_false(tmp_path: Path) -> None:
    t0 = 1_796_000_000_000
    cfg = bp.BorosPaperConfig(hold_to_maturity=False)
    assert cfg.exit_edge_apr_pct == -25.0
    assert cfg.exit_confirm_ticks == 3
    snap0 = {
        "observed_at_ms": t0,
        "markets": [
            _make_boros_mkt(market_id=9, symbol="HL-BTC", underlying="BTC", days_to_maturity=30.0, best_bid=30.0, best_ask=31.0, floating=10.0, mark=30.0).to_dict()
        ],
    }
    bp.run_boros_paper_tick(state_dir=tmp_path, cfg=cfg, now_ms=t0, snapshot=snap0)

    # -20% edge (above -25%) holds; -30% edge holds for 2 ticks, exits on 3rd tick
    for k, flt in enumerate((50.0, 60.0, 60.0, 60.0), start=1):
        tk = t0 + k * 3_600_000
        res = bp.run_boros_paper_tick(
            state_dir=tmp_path,
            cfg=cfg,
            now_ms=tk,
            snapshot={
                "observed_at_ms": tk,
                "markets": [
                    _make_boros_mkt(market_id=9, symbol="HL-BTC", underlying="BTC", days_to_maturity=29.5 - 0.1 * k, best_bid=30.0, best_ask=31.0, floating=flt, mark=30.0).to_dict()
                ],
            },
        )
        if k < 4:
            assert "9" in res["state"]["positions"]
        else:
            assert res["state"]["positions"] == {}
            assert res["trades"][-1]["reason"].startswith("edge_inverted(")


def test_f5_boros_rejects_invalid_floating_apr_pct(tmp_path: Path) -> None:
    t0 = 1_796_000_000_000
    for idx, bad_float in enumerate((float("nan"), None, float("inf"), float("-inf"), False, True, "bad")):
        d = tmp_path / f"boros_invalid_float_{idx}"
        snap = {
            "observed_at_ms": t0,
            "markets": [
                {
                    "market_id": 999,
                    "name": "CORRUPT",
                    "symbol": "ETH",
                    "underlying": "ETH",
                    "days_to_maturity": 30.0,
                    "best_bid_apr_pct": 25.0,
                    "best_ask_apr_pct": 25.5,
                    "floating_apr_pct": bad_float,
                    "mark_apr_pct": 25.25,
                    "is_actionable": True,
                }
            ],
        }
        res = bp.run_boros_paper_tick(state_dir=d, now_ms=t0, snapshot=snap)
        assert res["state"]["positions"] == {}
        assert res["trades"] == []


# --------------------------------------------------------------------------- F6: HIP-3 Oracle Divergence


def test_f6_hip3_rolling_median_oracle_div_block_and_allowlist(tmp_path: Path) -> None:
    t0 = 1_796_000_000_000
    cfg = hp.Hip3PaperConfig(
        min_clean_streak=2,
        min_streak_spacing_hours=0.4,
        min_tick_interval_ms=1_200_000,
        block_off_hours_entries=False,
    )
    # NVDA has persistent 7.0 bps > 5.0 bps median (blocked!)
    # MU has [2.0, 2.0, 8.0] -> median 2.0 <= 5.0 bps (allowed!)
    # SKHX is in allowlist at 8.0 bps -> allowed!
    # AAOI is in allowlist at 20.0 bps (> 15 bps single-tick hard cap) -> STILL blocked!
    mkts_seq = [
        [
            _hip3_mkt("io", "NVDA", 100.0, 60.0, oracle=100.07),
            _hip3_mkt("xyz", "NVDA", 100.0, 5.0, oracle=100.00),
            _hip3_mkt("io", "MU", 100.0, 60.0, oracle=100.02),
            _hip3_mkt("xyz", "MU", 100.0, 5.0, oracle=100.00),
            _hip3_mkt("io", "SKHX", 100.0, 60.0, oracle=100.08),
            _hip3_mkt("xyz", "SKHX", 100.0, 5.0, oracle=100.00),
            _hip3_mkt("io", "AAOI", 100.0, 60.0, oracle=100.20),
            _hip3_mkt("xyz", "AAOI", 100.0, 5.0, oracle=100.00),
        ],
        [
            _hip3_mkt("io", "NVDA", 100.0, 60.0, oracle=100.07),
            _hip3_mkt("xyz", "NVDA", 100.0, 5.0, oracle=100.00),
            _hip3_mkt("io", "MU", 100.0, 60.0, oracle=100.02),
            _hip3_mkt("xyz", "MU", 100.0, 5.0, oracle=100.00),
            _hip3_mkt("io", "SKHX", 100.0, 60.0, oracle=100.08),
            _hip3_mkt("xyz", "SKHX", 100.0, 5.0, oracle=100.00),
            _hip3_mkt("io", "AAOI", 100.0, 60.0, oracle=100.20),
            _hip3_mkt("xyz", "AAOI", 100.0, 5.0, oracle=100.00),
        ],
        [
            _hip3_mkt("io", "NVDA", 100.0, 60.0, oracle=100.07),
            _hip3_mkt("xyz", "NVDA", 100.0, 5.0, oracle=100.00),
            _hip3_mkt("io", "MU", 100.0, 60.0, oracle=100.08),  # single-tick 8 bps but median=2.0!
            _hip3_mkt("xyz", "MU", 100.0, 5.0, oracle=100.00),
            _hip3_mkt("io", "SKHX", 100.0, 60.0, oracle=100.08),
            _hip3_mkt("xyz", "SKHX", 100.0, 5.0, oracle=100.00),
            _hip3_mkt("io", "AAOI", 100.0, 60.0, oracle=100.20),
            _hip3_mkt("xyz", "AAOI", 100.0, 5.0, oracle=100.00),
        ],
    ]
    res = {}
    for k, mkts in enumerate(mkts_seq):
        res = hp.run_hip3_paper_tick(
            state_dir=tmp_path,
            cfg=cfg,
            now_ms=t0 + k * 3_600_000,
            markets=mkts,
            book_fetcher=lambda _s: _book(100.0),
        )
    st = res["state"]
    assert "NVDA" not in st["positions"]
    assert "AAOI" not in st["positions"]
    assert "MU" in st["positions"]
    assert "SKHX" in st["positions"]
    assert res["gated_stats"]["skipped_oracle_median"] >= 1
    assert st["median_oracle_div_bps_by_key"]["NVDA:io:NVDA->xyz:NVDA"] == pytest.approx(7.0, abs=0.05)
    assert st["median_oracle_div_bps_by_key"]["MU:io:MU->xyz:MU"] == pytest.approx(2.0, abs=0.05)


# --------------------------------------------------------------------------- F4: Auto-Sweep & 0-Pos Pool


@pytest.mark.parametrize("sleeve", ["cross_dex", "cex_dex", "hip3"])
def test_f4_treasury_auto_sweep_zero_pos_and_signal_pullback(tmp_path: Path, sleeve: str) -> None:
    t0 = 1_796_000_000_000
    apr = 5.5

    def _run(ts: int, *, active: bool) -> dict:
        if sleeve == "cross_dex":
            cfg = crdp.CrossDexPaperConfig(
                starting_capital_usd=50_000.0,
                min_persistence_ticks=1,
                idle_cash_lending_apr_pct=apr,
            )
            hl_q = {"ETH": _dex_q("hyperliquid", "ETH", "ETH", 2000.0, 50.0)} if active else {}
            lt_q = {"ETH": _dex_q("lighter", "ETH", "ETH", 2000.0, 0.0)} if active else {}
            return crdp.run_cross_dex_paper_tick(
                None,  # type: ignore[arg-type]
                state_dir=tmp_path,
                cfg=cfg,
                now_ms=ts,
                hl_quotes=hl_q,
                lighter_quotes=lt_q,
                extended_quotes={},
                book_fetcher=lambda _d, _s: _book(2000.0),
            )
        if sleeve == "cex_dex":
            cfg = cxdp.CexDexPaperConfig(
                starting_capital_usd=100_000.0,
                min_persistence_ticks=1,
                idle_cash_lending_apr_pct=apr,
            )
            hl_q = {"ETH": _dex_q("hyperliquid", "ETH", "ETH", 2000.0, 125.0)} if active else {}
            cex_q = {"okx": {"ETH": _dex_q("okx", "ETH", "ETH-USDT-SWAP", 2000.0, 2.0)} if active else {}, "bybit": {}, "binance": {}}
            return cxdp.run_cex_dex_paper_tick(
                state_dir=tmp_path,
                cfg=cfg,
                now_ms=ts,
                hl_quotes=hl_q,
                cex_quotes_by_venue=cex_q,
                book_fetcher=lambda _v, _s, _c="": _book(2000.0),
            )
        cfg = hp.Hip3PaperConfig(
            starting_capital_usd=50_000.0,
            min_clean_streak=1,
            block_off_hours_entries=False,
            idle_cash_lending_apr_pct=apr,
        )
        mkts = [_hip3_mkt("io", "NVDA", 150.0, 55.0), _hip3_mkt("xyz", "NVDA", 150.0, 5.0)] if active else []
        return hp.run_hip3_paper_tick(
            state_dir=tmp_path,
            cfg=cfg,
            now_ms=ts,
            markets=mkts,
            book_fetcher=lambda _s: _book(150.0),
        )

    # Tick 0 & Tick 1 (+4h): 0 positions -> 100% capital in centralized Treasury pool
    r0 = _run(t0, active=False)
    st0 = r0["state"]
    assert st0["free_cash_usd"] == 0.0
    assert st0["in_centralized_treasury"] is True
    assert st0["swept_treasury_usd"] == pytest.approx(st0["equity_usd"], abs=0.05)

    r1 = _run(t0 + 4 * 3_600_000, active=False)
    st1 = r1["state"]
    expected_yield = st0["equity_usd"] * (apr / 100.0 / 8760.0) * 4.0
    assert st1["cum_idle_yield_usd"] == pytest.approx(expected_yield, abs=1e-2)
    assert st1["cum_tier0_lending_yield_usd"] == pytest.approx(expected_yield, abs=1e-2)
    assert st1["free_cash_usd"] == 0.0
    assert st1["in_centralized_treasury"] is True

    # Tick 2 (+8h): Signal opens position -> pulls capital back from centralized pool & retains <= 10% buffer
    r2 = _run(t0 + 8 * 3_600_000, active=True)
    st2 = r2["state"]
    assert len(st2["positions"]) == 1
    assert st2["in_centralized_treasury"] is False
    assert st2["capital_pullback_on_signal"] is True
    assert st2["capital_pulled_back_usd"] > 0.0
    assert 0.0 < st2["free_cash_usd"] <= st2["equity_usd"] * 0.10 + 0.05
    assert st2["swept_treasury_usd"] > 0.0

    # Tick 3 (+12h): Next tick retains full equity (no lost swept cash!)
    r3 = _run(t0 + 12 * 3_600_000, active=True)
    st3 = r3["state"]
    assert st3["equity_usd"] > st2["equity_usd"] * 0.99
    if sleeve == "cex_dex":
        vb = st3["risk_telemetry"]["venue_breakdown_usd"]
        assert "HyperEVM Lending (Morpho/Felix)" in vb
        assert sum(vb.values()) == pytest.approx(st3["equity_usd"], abs=1.0)


# --------------------------------------------------------------------------- F7: Asymmetric Cost-Aware Exit Hysteresis


@pytest.mark.parametrize("sleeve", ["cross_dex", "cex_dex", "hip3"])
def test_f7_carry_asymmetric_hysteresis_holds_zero_and_minus5_and_exits_ewma_or_hard_flip(
    tmp_path: Path, sleeve: str
) -> None:
    t0 = 1_796_000_000_000

    def _run_case(sub_dir: Path, spread_seq: list[float], *, dt_step_h: int = 4) -> list[dict]:
        outs = []
        for k, sp in enumerate(spread_seq):
            ts = t0 + k * dt_step_h * 3_600_000
            if sleeve == "cross_dex":
                cfg = crdp.CrossDexPaperConfig(
                    min_persistence_ticks=1,
                    min_hold_hours_before_soft_exit=8.0,
                )
                out = crdp.run_cross_dex_paper_tick(
                    None,  # type: ignore[arg-type]
                    state_dir=sub_dir,
                    cfg=cfg,
                    now_ms=ts,
                    hl_quotes={"ETH": _dex_q("hyperliquid", "ETH", "ETH", 2000.0, sp)},
                    lighter_quotes={"ETH": _dex_q("lighter", "ETH", "ETH", 2000.0, 0.0)},
                    extended_quotes={},
                    book_fetcher=lambda _d, _s: _book(2000.0),
                )
            elif sleeve == "cex_dex":
                cfg = cxdp.CexDexPaperConfig(
                    min_persistence_ticks=1,
                    min_hold_hours_before_soft_exit=8.0,
                )
                out = cxdp.run_cex_dex_paper_tick(
                    state_dir=sub_dir,
                    cfg=cfg,
                    now_ms=ts,
                    hl_quotes={"ETH": _dex_q("hyperliquid", "ETH", "ETH", 2000.0, sp)},
                    cex_quotes_by_venue={"okx": {"ETH": _dex_q("okx", "ETH", "ETH-USDT-SWAP", 2000.0, 0.0)}, "bybit": {}, "binance": {}},
                    book_fetcher=lambda _v, _s, _c="": _book(2000.0),
                )
            else:
                cfg = hp.Hip3PaperConfig(
                    min_clean_streak=1,
                    block_off_hours_entries=False,
                    min_hold_hours_before_soft_exit=8.0,
                )
                out = hp.run_hip3_paper_tick(
                    state_dir=sub_dir,
                    cfg=cfg,
                    now_ms=ts,
                    markets=[_hip3_mkt("io", "NVDA", 150.0, sp), _hip3_mkt("xyz", "NVDA", 150.0, 0.0)],
                    book_fetcher=lambda _s: _book(150.0),
                )
            outs.append(out)
        return outs

    # 1. Open at +120% APR, then drop to 0% and -5% for multiple ticks -> MUST HOLD (no churn!)
    hold_outs = _run_case(tmp_path / "hold", [120.0, 0.0, -5.0, -5.0, -5.0])
    assert len(hold_outs[0]["state"]["positions"]) == 1
    for o in hold_outs[1:]:
        assert len(o["state"]["positions"]) == 1
    pos_last = next(iter(hold_outs[-1]["state"]["positions"].values()))
    assert "ewma_spread_apr_pct" in pos_last
    assert pos_last["ewma_spread_apr_pct"] < 120.0

    # 2. Sustained -19% APR (> -20% hard_flip!) drags 8h EWMA below -18.0% -> EXITS via EWMA hysteresis!
    ewma_outs = _run_case(tmp_path / "ewma", [125.0, 125.0] + [-19.0] * 18)
    assert ewma_outs[-1]["state"]["positions"] == {}
    if sleeve == "cross_dex":
        close_rows = [t for o in ewma_outs for t in o["trades"] if t["action"] == "CLOSE"]
        assert close_rows
        assert normalize_exit_reason(close_rows[0]["exit_reason"]) == "below_exit_threshold"

    # 3. Hard flip (-22%): holds 1st tick, closes after 2nd tick (monotonic with min_negative_exit_ticks=2)
    hf_seq = [120.0, 120.0, -22.0, -22.0]
    hf_outs = _run_case(tmp_path / "hard_flip", hf_seq)
    assert len(hf_outs[2]["state"]["positions"]) == 1  # held on 1st -22% tick
    assert hf_outs[-1]["state"]["positions"] == {}
    if sleeve == "hip3":
        # Non-growth / soft-hold-gated pair still enforces hard_flip_confirm_ticks=3
        cfg_hf3 = hp.Hip3PaperConfig(
            min_clean_streak=1,
            block_off_hours_entries=False,
            min_hold_hours_before_soft_exit=24.0,
            hard_flip_confirm_ticks=3,
        )
        hf3_outs = []
        for k, sp in enumerate([120.0, 120.0, -22.0, -22.0, -22.0]):
            hf3_outs.append(
                hp.run_hip3_paper_tick(
                    state_dir=tmp_path / "hard_flip_3",
                    cfg=cfg_hf3,
                    now_ms=t0 + k * 4 * 3_600_000,
                    markets=[
                        _hip3_mkt("io", "NVDA", 150.0, sp, growth_mode=False),
                        _hip3_mkt("xyz", "NVDA", 150.0, 0.0, growth_mode=False),
                    ],
                    book_fetcher=lambda _s: _book(150.0),
                )
            )
        assert len(hf3_outs[2]["state"]["positions"]) == 1
        assert len(hf3_outs[3]["state"]["positions"]) == 1
        assert hf3_outs[4]["state"]["positions"] == {}
    if sleeve == "cross_dex":
        close_row = [t for t in hf_outs[-1]["trades"] if t["action"] == "CLOSE"][0]
        assert close_row["exit_reason"].startswith("hard_flip(")
        assert normalize_exit_reason(close_row["exit_reason"]) == "spread_inverted"

    # 4. Instant emergency flip (-52% <= -50%): closes on 1st tick!
    emg_outs = _run_case(tmp_path / "emergency", [120.0, -52.0])
    assert emg_outs[0]["state"]["positions"] != {}
    assert emg_outs[1]["state"]["positions"] == {}


# --------------------------------------------------------------------------- F8 & F9: Entry Gates


def test_f8_half_life_estimator_and_entry_gate_across_sleeves(tmp_path: Path) -> None:
    t0 = 1_796_000_000_000
    # AR(1) estimator unit checks
    flat_samples = [[t0 + i * 4 * 3_600_000, 50.0 + (0.2 if i % 2 == 0 else -0.2)] for i in range(8)]
    assert crdp.estimate_carry_half_life_hours(flat_samples, spread_apr=50.0) == pytest.approx(72.0)

    decaying_samples = [[t0 + i * 4 * 3_600_000, 140.0 * (0.55 ** i)] for i in range(8)]
    hl_decay = crdp.estimate_carry_half_life_hours(decaying_samples, spread_apr=50.0)
    assert hl_decay < 10.0

    # Inject fast-decaying history so Expected_Half_Life / Breakeven_Hours < 2.5 blocks entry even at high current APR!
    # Cross-DEX
    cd_dir = tmp_path / "cd"
    cd_dir.mkdir()
    (cd_dir / "state.json").write_text(
        json.dumps(
            {
                "starting_capital_usd": 50_000.0,
                "equity_usd": 50_000.0,
                "positions": {},
                "spread_history_by_key": {"ETH@lighter:Short HL / Long lighter": decaying_samples},
            }
        ),
        encoding="utf-8",
    )
    r_cd = crdp.run_cross_dex_paper_tick(
        None,  # type: ignore[arg-type]
        state_dir=cd_dir,
        cfg=crdp.CrossDexPaperConfig(min_persistence_ticks=1, enable_basis_carry_combo=False),
        now_ms=t0 + 9 * 4 * 3_600_000,
        hl_quotes={"ETH": _dex_q("hyperliquid", "ETH", "ETH", 2000.0, 26.0)},
        lighter_quotes={"ETH": _dex_q("lighter", "ETH", "ETH", 2000.0, 0.0)},
        extended_quotes={},
        book_fetcher=lambda _d, _s: _book(2000.0),
    )
    assert r_cd["state"]["positions"] == {}
    assert r_cd["gated_stats"]["skipped_half_life"] == 1

    # CEX-DEX
    cxd_dir = tmp_path / "cxd"
    cxd_dir.mkdir()
    (cxd_dir / "state.json").write_text(
        json.dumps(
            {
                "starting_capital_usd": 100_000.0,
                "equity_usd": 100_000.0,
                "positions": {},
                "spread_history_by_key": {"ETH@okx:short_hl": decaying_samples},
            }
        ),
        encoding="utf-8",
    )
    r_cxd = cxdp.run_cex_dex_paper_tick(
        state_dir=cxd_dir,
        cfg=cxdp.CexDexPaperConfig(min_persistence_ticks=1),
        now_ms=t0 + 9 * 4 * 3_600_000,
        hl_quotes={"ETH": _dex_q("hyperliquid", "ETH", "ETH", 2000.0, 125.0)},
        cex_quotes_by_venue={"okx": {"ETH": _dex_q("okx", "ETH", "ETH-USDT-SWAP", 2000.0, 2.0)}, "bybit": {}, "binance": {}},
        book_fetcher=lambda _v, _s, _c="": _book(2000.0),
    )
    assert r_cxd["state"]["positions"] == {}
    assert r_cxd["state"]["recent_gate_rejections"][-1]["reason_raw"] == "half_life_gate"

    # HIP-3
    hp_dir = tmp_path / "hp"
    hp_dir.mkdir()
    (hp_dir / "state.json").write_text(
        json.dumps(
            {
                "starting_capital_usd": 50_000.0,
                "equity_usd": 50_000.0,
                "positions": {},
                "apr_history_by_key": {"NVDA:io:NVDA->xyz:NVDA": decaying_samples},
            }
        ),
        encoding="utf-8",
    )
    r_hp = hp.run_hip3_paper_tick(
        state_dir=hp_dir,
        cfg=hp.Hip3PaperConfig(min_clean_streak=1, block_off_hours_entries=False),
        now_ms=t0 + 9 * 4 * 3_600_000,
        markets=[_hip3_mkt("io", "NVDA", 150.0, 28.0), _hip3_mkt("xyz", "NVDA", 150.0, 0.0)],
        book_fetcher=lambda _s: _book(150.0),
    )
    assert r_hp["state"]["positions"] == {}
    assert r_hp["gated_stats"]["skipped_half_life"] == 1


def test_f9_cross_dex_and_cex_dex_entry_apr_and_maker_vs_taker_breakeven(tmp_path: Path) -> None:
    t0 = 1_796_000_000_000
    assert crdp.CrossDexPaperConfig().entry_apr_pct == 22.0
    assert cxdp.CexDexPaperConfig().entry_apr_pct == 22.0

    # 1. entry_apr = 20% < 22% forbidden by default in both Cross-DEX and CEX-DEX
    r_cd_low = crdp.run_cross_dex_paper_tick(
        None,  # type: ignore[arg-type]
        state_dir=tmp_path / "cd_low",
        cfg=crdp.CrossDexPaperConfig(min_persistence_ticks=1),
        now_ms=t0,
        hl_quotes={"ETH": _dex_q("hyperliquid", "ETH", "ETH", 2000.0, 20.0)},
        lighter_quotes={"ETH": _dex_q("lighter", "ETH", "ETH", 2000.0, 0.0)},
        extended_quotes={},
        book_fetcher=lambda _d, _s: _book(2000.0),
    )
    assert r_cd_low["state"]["positions"] == {}

    r_cxd_low = cxdp.run_cex_dex_paper_tick(
        state_dir=tmp_path / "cxd_low",
        cfg=cxdp.CexDexPaperConfig(min_persistence_ticks=1),
        now_ms=t0,
        hl_quotes={"ETH": _dex_q("hyperliquid", "ETH", "ETH", 2000.0, 20.0)},
        cex_quotes_by_venue={"okx": {"ETH": _dex_q("okx", "ETH", "ETH-USDT-SWAP", 2000.0, 0.0)}, "bybit": {}, "binance": {}},
        book_fetcher=lambda _v, _s, _c="": _book(2000.0),
    )
    assert r_cxd_low["state"]["positions"] == {}

    # 2. Cross-DEX breakeven gate: Extended RT = 8.5 bps (maker) vs 16.5 bps (taker with 2 bps slip)
    # At 25% APR (0.2854 bps/h): maker BE = 8.5 / 0.2854 = 29.8h (> 24h cap -> REJECTED!)
    r_cd_m24 = crdp.run_cross_dex_paper_tick(
        None,  # type: ignore[arg-type]
        state_dir=tmp_path / "cd_m24",
        cfg=crdp.CrossDexPaperConfig(min_persistence_ticks=1, enable_basis_carry_combo=False),
        now_ms=t0,
        hl_quotes={"ETH": _dex_q("hyperliquid", "ETH", "ETH", 2000.0, 25.0)},
        lighter_quotes={},
        extended_quotes={"ETH": _dex_q("extended", "ETH", "ETH", 2000.0, 0.0)},
        book_fetcher=lambda _d, _s: _book(2000.0),
    )
    assert r_cd_m24["state"]["positions"] == {}
    assert r_cd_m24["gated_stats"]["skipped_breakeven"] == 1

    # Lighter taker: RT = 10.5 + 2*2 = 14.5 bps (with 2 bps spread book -> adverse basis 2 -> 16.5).
    # Wait: use 45% APR under taker -> BE = 16.5 / 0.5137 = 32.1h (>24h, <=36h -> REJECTED by 24h if maker, ACCEPTED under 36h taker if HL/BE >= 2.5? 72/32.1=2.24, so set min_hl_ratio=0 for pure BE test)
    r_cd_t36_ok = crdp.run_cross_dex_paper_tick(
        None,  # type: ignore[arg-type]
        state_dir=tmp_path / "cd_t36_ok",
        cfg=crdp.CrossDexPaperConfig(
            min_persistence_ticks=1,
            enable_basis_carry_combo=False,
            use_hl_maker_fee=False,
            use_passive_alo=False,
            min_half_life_to_breakeven_ratio=0.0,
        ),
        now_ms=t0,
        hl_quotes={"ETH": _dex_q("hyperliquid", "ETH", "ETH", 2000.0, 45.0)},
        lighter_quotes={"ETH": _dex_q("lighter", "ETH", "ETH", 2000.0, 0.0)},
        extended_quotes={},
        book_fetcher=lambda _d, _s: _book(2000.0),
    )
    assert "ETH" in r_cd_t36_ok["state"]["positions"]

    # Taker at 30% APR -> BE > 36h -> REJECTED!
    r_cd_t36_blk = crdp.run_cross_dex_paper_tick(
        None,  # type: ignore[arg-type]
        state_dir=tmp_path / "cd_t36_blk",
        cfg=crdp.CrossDexPaperConfig(
            min_persistence_ticks=1,
            enable_basis_carry_combo=False,
            use_hl_maker_fee=False,
            use_passive_alo=False,
            min_half_life_to_breakeven_ratio=0.0,
        ),
        now_ms=t0,
        hl_quotes={"ETH": _dex_q("hyperliquid", "ETH", "ETH", 2000.0, 30.0)},
        lighter_quotes={"ETH": _dex_q("lighter", "ETH", "ETH", 2000.0, 0.0)},
        extended_quotes={},
        book_fetcher=lambda _d, _s: _book(2000.0),
    )
    assert r_cd_t36_blk["state"]["positions"] == {}
    assert r_cd_t36_blk["gated_stats"]["skipped_breakeven"] == 1


# --------------------------------------------------------------------------- F11: ALO Execution & Safety


@pytest.mark.parametrize("sleeve", ["cross_dex", "cex_dex", "hip3"])
def test_f11_alo_maker_entry_exit_metadata_and_post_only_guard(tmp_path: Path, sleeve: str) -> None:
    t0 = 1_796_000_000_000

    def _run_pair(sub: Path, seq: list[float]) -> list[dict]:
        outs = []
        for k, sp in enumerate(seq):
            ts = t0 + k * 4 * 3_600_000
            if sleeve == "cross_dex":
                outs.append(
                    crdp.run_cross_dex_paper_tick(
                        None,  # type: ignore[arg-type]
                        state_dir=sub,
                        cfg=crdp.CrossDexPaperConfig(min_persistence_ticks=1),
                        now_ms=ts,
                        hl_quotes={"ETH": _dex_q("hyperliquid", "ETH", "ETH", 2000.0, sp)},
                        lighter_quotes={"ETH": _dex_q("lighter", "ETH", "ETH", 2000.0, 0.0)},
                        extended_quotes={},
                        book_fetcher=lambda _d, _s: _book(2000.0, spread_bps=2.0),
                    )
                )
            elif sleeve == "cex_dex":
                outs.append(
                    cxdp.run_cex_dex_paper_tick(
                        state_dir=sub,
                        cfg=cxdp.CexDexPaperConfig(min_persistence_ticks=1),
                        now_ms=ts,
                        hl_quotes={"ETH": _dex_q("hyperliquid", "ETH", "ETH", 2000.0, sp)},
                        cex_quotes_by_venue={"okx": {"ETH": _dex_q("okx", "ETH", "ETH-USDT-SWAP", 2000.0, 0.0)}, "bybit": {}, "binance": {}},
                        book_fetcher=lambda _v, _s, _c="": _book(2000.0, spread_bps=2.0),
                    )
                )
            else:
                outs.append(
                    hp.run_hip3_paper_tick(
                        state_dir=sub,
                        cfg=hp.Hip3PaperConfig(min_clean_streak=1, block_off_hours_entries=False),
                        now_ms=ts,
                        markets=[_hip3_mkt("io", "NVDA", 150.0, sp), _hip3_mkt("xyz", "NVDA", 150.0, 0.0)],
                        book_fetcher=lambda _s: _book(150.0, spread_bps=2.0),
                    )
                )
        return outs

    # Open and emergency-exit normally -> both OPEN and CLOSE use ALO
    res_list = _run_pair(tmp_path / "alo_ok", [125.0, -55.0])
    t_key = "trades_this_tick" if sleeve == "cex_dex" else "trades"
    open_trades = [t for t in res_list[0][t_key] if t["action"] == "OPEN"]
    close_trades = [t for t in res_list[1][t_key] if t["action"] == "CLOSE"]
    assert len(open_trades) == 1 and len(close_trades) == 1
    assert open_trades[0]["execution_tif"] == "Alo"
    assert open_trades[0]["post_only_safe"] is True
    assert open_trades[0]["limit_px"] > 0.0
    assert close_trades[0]["execution_tif"] == "Alo"
    assert close_trades[0]["post_only_safe"] is True
    assert close_trades[0]["limit_px"] > 0.0

    # Non-crossing check: short HL on ETH/NVDA -> entry limit_px > best_bid (sell), exit limit_px < best_ask (buy)
    if sleeve in {"cross_dex", "cex_dex"}:
        assert open_trades[0]["limit_px"] > 2000.0 - 0.2
        assert close_trades[0]["limit_px"] < 2000.0 + 0.2
    else:
        assert open_trades[0]["limit_px"] > 150.0 - 0.015
        assert close_trades[0]["limit_px"] < 150.0 + 0.015
        assert res_list[0]["state"]["positions"]["NVDA"]["entry_fee_bps"] == pytest.approx(0.6)

    # Unsafe ALO quote (post_only_safe=False) blocks entry cleanly
    from hl_quant import hl_mm_avellaneda_stoikov as mm_as

    real_fn = mm_as.compute_passive_execution_quote

    def _unsafe_quote(*args, **kwargs):
        q = real_fn(*args, **kwargs)
        return replace(q, post_only_safe=False, halt_reason="one_tick_floor_no_post_only_buy")

    with patch("hl_quant.hl_mm_avellaneda_stoikov.compute_passive_execution_quote", side_effect=_unsafe_quote):
        blk = _run_pair(tmp_path / "alo_blk", [125.0])[0]
    assert blk["state"]["positions"] == {}


def test_m2_cli_runners_expose_expected_defaults() -> None:
    runner = CliRunner()
    for mod_name, expected_flags in (
        (
            "run_hl_boros_paper_tick",
            ["--min-spread-apr-pct", "--max-breakeven-ttm-ratio", "--hold-to-maturity", "--exit-edge-apr-pct", "--exit-confirm-ticks"],
        ),
        (
            "run_hl_hip3_paper_tick",
            ["--max-median-oracle-div-bps", "--oracle-div-allowlist", "--margin-buffer-share", "--idle-cash-lending-apr-pct", "--use-passive-alo"],
        ),
        (
            "run_hl_cross_dex_paper_tick",
            ["--ewma-exit-apr-pct", "--min-half-life-to-breakeven-ratio", "--margin-buffer-share", "--idle-cash-lending-apr-pct", "--use-passive-alo"],
        ),
        (
            "run_hl_cex_dex_paper_tick",
            [
                "--ewma-exit-apr-pct",
                "--min-half-life-to-breakeven-ratio",
                "--margin-buffer-share",
                "--idle-cash-lending-apr-pct",
                "--use-maker-fees",
                "--no-use-maker-fees",
                "--use-passive-alo",
                "--no-use-passive-alo",
            ],
        ),
    ):
        res = runner.invoke(_load_cli_app(mod_name), ["--help"], env={"COLUMNS": "200", "NO_COLOR": "1"})
        assert res.exit_code == 0, res.output
        plain_output = re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", res.output)
        for flag in expected_flags:
            assert flag in plain_output, f"{flag} missing in {mod_name} --help"

    # Verify CEX-DEX CLI entry_apr_pct default = 22.0 and Cross-DEX CLI = 35.0
    cxd_src = (SCRIPTS_DIR / "run_hl_cex_dex_paper_tick.py").read_text(encoding="utf-8")
    cr_src = (SCRIPTS_DIR / "run_hl_cross_dex_paper_tick.py").read_text(encoding="utf-8")
    assert "entry_apr_pct: float = typer.Option(22.0" in cxd_src
    assert "entry_apr_pct: float = typer.Option(35.0" in cr_src


def test_m2_no_circular_imports() -> None:
    for mod_name in (
        "hl_quant.hl_autopilot",
        "hl_quant.hl_mm_avellaneda_stoikov",
        "hl_quant.hl_boros_paper",
        "hl_quant.hl_hip3_paper",
        "hl_quant.hl_cross_dex_paper",
        "hl_quant.hl_cex_dex_paper",
    ):
        mod = importlib.import_module(mod_name)
        importlib.reload(mod)
    assert httpx is not None


def test_r2_single_flag_alo_maker_vs_taker_predicates_and_execution(tmp_path: Path) -> None:
    t0 = 1_796_000_000_000

    # 1. Cross-DEX single-flag toggles
    for cfg_cd in (
        crdp.CrossDexPaperConfig(use_hl_maker_fee=False),
        crdp.CrossDexPaperConfig(use_passive_alo=False),
    ):
        assert cfg_cd.use_alo_maker_active is False
        assert cfg_cd.eff_hl_fee_bps == pytest.approx(4.5)
        assert cfg_cd.eff_max_breakeven_hours == pytest.approx(36.0)

    # Cross-DEX single-flag taker at 45% APR (~32.1h BE) must be accepted under 36h taker cap and execute as Ioc
    for idx, cfg_open in enumerate(
        (
            crdp.CrossDexPaperConfig(
                min_persistence_ticks=1,
                enable_basis_carry_combo=False,
                use_hl_maker_fee=False,
                min_half_life_to_breakeven_ratio=0.0,
            ),
            crdp.CrossDexPaperConfig(
                min_persistence_ticks=1,
                enable_basis_carry_combo=False,
                use_passive_alo=False,
                min_half_life_to_breakeven_ratio=0.0,
            ),
        )
    ):
        sub = tmp_path / f"cd_{idx}"
        r_open = crdp.run_cross_dex_paper_tick(
            None,  # type: ignore[arg-type]
            state_dir=sub,
            cfg=cfg_open,
            now_ms=t0,
            hl_quotes={"ETH": _dex_q("hyperliquid", "ETH", "ETH", 2000.0, 45.0)},
            lighter_quotes={"ETH": _dex_q("lighter", "ETH", "ETH", 2000.0, 0.0)},
            extended_quotes={},
            book_fetcher=lambda _d, _s: _book(2000.0),
        )
        assert "ETH" in r_open["state"]["positions"]
        tr_open = [t for t in r_open["trades"] if t["action"] == "OPEN"][0]
        assert tr_open["execution_tif"] == "Ioc"
        assert tr_open["limit_px"] is None
        assert tr_open["post_only_safe"] is False

        r_close = crdp.run_cross_dex_paper_tick(
            None,  # type: ignore[arg-type]
            state_dir=sub,
            cfg=cfg_open,
            now_ms=t0 + 4 * 3_600_000,
            hl_quotes={"ETH": _dex_q("hyperliquid", "ETH", "ETH", 2000.0, -55.0)},
            lighter_quotes={"ETH": _dex_q("lighter", "ETH", "ETH", 2000.0, 0.0)},
            extended_quotes={},
            book_fetcher=lambda _d, _s: _book(2000.0),
        )
        tr_close = [t for t in r_close["trades"] if t["action"] == "CLOSE"][0]
        assert tr_close["execution_tif"] == "Ioc"
        assert tr_close["limit_px"] is None
        assert tr_close["post_only_safe"] is False

    # 2. CEX-DEX single-flag toggles
    for cfg_cxd in (
        cxdp.CexDexPaperConfig(use_hl_maker_fee=False),
        cxdp.CexDexPaperConfig(use_passive_alo=False),
    ):
        assert cfg_cxd.use_alo_maker_active is False
        assert cfg_cxd.hl_alo_active is False
        assert cfg_cxd.cex_alo_active is False
        assert cfg_cxd.eff_max_payback_hours == pytest.approx(36.0)
        assert cfg_cxd.one_way_hl_bps == pytest.approx(4.5)
        assert cfg_cxd.one_way_cex_bps == pytest.approx(5.0)

    for idx, cfg_cxd_exec in enumerate(
        (
            cxdp.CexDexPaperConfig(min_persistence_ticks=1, use_hl_maker_fee=False, min_half_life_to_breakeven_ratio=0.0),
            cxdp.CexDexPaperConfig(min_persistence_ticks=1, use_passive_alo=False, min_half_life_to_breakeven_ratio=0.0),
        )
    ):
        sub = tmp_path / f"cxd_{idx}"
        r_cxd_open = cxdp.run_cex_dex_paper_tick(
            state_dir=sub,
            cfg=cfg_cxd_exec,
            now_ms=t0,
            hl_quotes={"ETH": _dex_q("hyperliquid", "ETH", "ETH", 2000.0, 125.0)},
            cex_quotes_by_venue={"okx": {"ETH": _dex_q("okx", "ETH", "ETH-USDT-SWAP", 2000.0, 0.0)}, "bybit": {}, "binance": {}},
            book_fetcher=lambda _v, _s, _c="": _book(2000.0),
        )
        tr_open = [t for t in r_cxd_open["trades_this_tick"] if t["action"] == "OPEN"][0]
        assert tr_open["execution_tif"] == "Ioc"
        assert tr_open["limit_px"] is None
        assert tr_open["post_only_safe"] is False

        r_cxd_close = cxdp.run_cex_dex_paper_tick(
            state_dir=sub,
            cfg=cfg_cxd_exec,
            now_ms=t0 + 4 * 3_600_000,
            hl_quotes={"ETH": _dex_q("hyperliquid", "ETH", "ETH", 2000.0, -55.0)},
            cex_quotes_by_venue={"okx": {"ETH": _dex_q("okx", "ETH", "ETH-USDT-SWAP", 2000.0, 0.0)}, "bybit": {}, "binance": {}},
            book_fetcher=lambda _v, _s, _c="": _book(2000.0),
        )
        tr_close = [t for t in r_cxd_close["trades_this_tick"] if t["action"] == "CLOSE"][0]
        assert tr_close["execution_tif"] == "Ioc"
        assert tr_close["limit_px"] is None
        assert tr_close["post_only_safe"] is False

    # 3. HIP-3 single-flag toggle (use_passive_alo=False with default use_taker_fees=False)
    cfg_hp = hp.Hip3PaperConfig(min_clean_streak=1, block_off_hours_entries=False, use_passive_alo=False)
    assert cfg_hp.use_alo_maker_active is False
    r_hp_open = hp.run_hip3_paper_tick(
        state_dir=tmp_path / "hp_no_alo",
        cfg=cfg_hp,
        now_ms=t0,
        markets=[_hip3_mkt("io", "NVDA", 150.0, 80.0), _hip3_mkt("xyz", "NVDA", 150.0, 0.0)],
        book_fetcher=lambda _s: _book(150.0),
    )
    pos_hp = r_hp_open["state"]["positions"]["NVDA"]
    tr_hp_open = [t for t in r_hp_open["trades"] if t["action"] == "OPEN"][0]
    assert pos_hp["entry_fee_bps"] == pytest.approx(1.8)
    assert tr_hp_open["execution_tif"] == "Ioc"
    assert tr_hp_open["limit_px"] is None
    assert tr_hp_open["post_only_safe"] is False

    r_hp_close = hp.run_hip3_paper_tick(
        state_dir=tmp_path / "hp_no_alo",
        cfg=cfg_hp,
        now_ms=t0 + 4 * 3_600_000,
        markets=[_hip3_mkt("io", "NVDA", 150.0, -55.0), _hip3_mkt("xyz", "NVDA", 150.0, 0.0)],
        book_fetcher=lambda _s: _book(150.0),
    )
    tr_hp_close = [t for t in r_hp_close["trades"] if t["action"] == "CLOSE"][0]
    assert tr_hp_close["execution_tif"] == "Ioc"
    assert tr_hp_close["limit_px"] is None
    assert tr_hp_close["post_only_safe"] is False


def test_r2_cex_dex_full_maker_exit_quotes_cex_leg_limit_px(tmp_path: Path) -> None:
    t0 = 1_796_000_000_000
    cfg = cxdp.CexDexPaperConfig(
        min_persistence_ticks=1,
        use_maker_fees=True,
        use_hl_maker_fee=True,
        use_passive_alo=True,
    )
    assert cfg.use_alo_maker_active is True
    assert cfg.hl_alo_active is True
    assert cfg.cex_alo_active is True

    r_open = cxdp.run_cex_dex_paper_tick(
        state_dir=tmp_path,
        cfg=cfg,
        now_ms=t0,
        hl_quotes={"ETH": _dex_q("hyperliquid", "ETH", "ETH", 2000.0, 125.0)},
        cex_quotes_by_venue={"okx": {"ETH": _dex_q("okx", "ETH", "ETH-USDT-SWAP", 2000.0, 0.0)}, "bybit": {}, "binance": {}},
        book_fetcher=lambda _v, _s, _c="": _book(2000.0, spread_bps=2.0),
    )
    open_row = [t for t in r_open["trades_this_tick"] if t["action"] == "OPEN"][0]
    assert open_row["execution_tif"] == "Alo"
    assert open_row["entry_hl_limit_px"] is not None
    assert open_row["entry_cex_limit_px"] is not None

    r_close = cxdp.run_cex_dex_paper_tick(
        state_dir=tmp_path,
        cfg=cfg,
        now_ms=t0 + 4 * 3_600_000,
        hl_quotes={"ETH": _dex_q("hyperliquid", "ETH", "ETH", 2000.0, -55.0)},
        cex_quotes_by_venue={"okx": {"ETH": _dex_q("okx", "ETH", "ETH-USDT-SWAP", 2000.0, 0.0)}, "bybit": {}, "binance": {}},
        book_fetcher=lambda _v, _s, _c="": _book(2000.0, spread_bps=2.0),
    )
    close_row = [t for t in r_close["trades_this_tick"] if t["action"] == "CLOSE"][0]
    assert close_row["execution_tif"] == "Alo"
    assert close_row["post_only_safe"] is True
    assert close_row["exit_hl_limit_px"] is not None and close_row["exit_hl_limit_px"] > 0.0
    assert close_row["exit_cex_limit_px"] is not None and close_row["exit_cex_limit_px"] > 0.0
    # Short HL / Long OKX exits by buying HL (< best ask) and selling OKX (> best bid)
    assert close_row["exit_hl_limit_px"] < 2000.0 + 0.2
    assert close_row["exit_cex_limit_px"] > 2000.0 - 0.2


def test_r2_cex_dex_subcent_treasury_yield_conservation_20m_36_ticks(tmp_path: Path) -> None:
    t0 = 1_796_000_000_000
    cfg = cxdp.CexDexPaperConfig(
        starting_capital_usd=2_000.0,
        idle_cash_lending_apr_pct=5.5,
        min_tick_interval_ms=1_200_000,
    )
    res = {}
    for k in range(36):
        res = cxdp.run_cex_dex_paper_tick(
            state_dir=tmp_path,
            cfg=cfg,
            now_ms=t0 + k * 1_200_000,
            hl_quotes={},
            cex_quotes_by_venue={"okx": {}, "bybit": {}, "binance": {}},
            book_fetcher=lambda _v, _s, _c="": ([], []),
        )
    st = res["state"]
    assert st["cum_idle_yield_usd"] == pytest.approx(0.147, abs=0.005)
    assert abs(st["equity_usd"] - (st["starting_capital_usd"] + st["cum_idle_yield_usd"])) < 0.01


def test_r2_estimate_carry_half_life_skips_none_and_non_numeric_samples() -> None:
    t0 = 1_796_000_000_000
    noisy = [
        [t0, 50.0],
        [None, 50.0],
        [t0 + 3_600_000, None],
        [t0 + 2 * 3_600_000, "bad"],
        [t0 + 3 * 3_600_000, True],
        [t0 + 4 * 3_600_000, 50.0],
    ]
    for mod in (crdp, cxdp, hp):
        res = mod.estimate_carry_half_life_hours(noisy, spread_apr=50.0)  # type: ignore[arg-type]
        assert res == pytest.approx(72.0)


def test_f7_persistence_clock_zero_spacing_preserves_4h_streaks_and_keeps_subhourly_gap_reset(
    tmp_path: Path,
) -> None:
    from hl_quant import persistence_clock as pc

    t0 = 1_700_000_000_000
    s1 = pc.advance_streak(None, qualifies=True, now_ms=t0, min_spacing_hours=0.0)
    s2 = pc.advance_streak(s1, qualifies=True, now_ms=t0 + 4 * 3_600_000, min_spacing_hours=0.0)
    assert s2["n"] == 2

    # Sub-hourly positive spacing (0.40h) still enforces the 2.0h gap reset
    p1 = pc.advance_streak(None, qualifies=True, now_ms=t0, min_spacing_hours=0.40)
    p2 = pc.advance_streak(p1, qualifies=True, now_ms=t0 + 1_800_000, min_spacing_hours=0.40)
    assert p2["n"] == 2
    p3 = pc.advance_streak(p2, qualifies=True, now_ms=t0 + 1_800_000 + int(2.2 * 3_600_000), min_spacing_hours=0.40)
    assert p3["n"] == 1

    # End-to-end Cross-DEX hard_flip confirmation with min_streak_spacing_hours=0.0 on 4h ticks
    cfg = crdp.CrossDexPaperConfig(
        min_persistence_ticks=1,
        enable_extended=False,
        use_ewma_entry_gate=False,
        min_half_life_to_breakeven_ratio=0.0,
        min_streak_spacing_hours=0.0,
        hard_flip_confirm_ticks=2,
    )
    bf = lambda _d, _c: _book(100.0, spread_bps=1.0)
    r0 = crdp.run_cross_dex_paper_tick(
        None,
        state_dir=tmp_path / "xd_zero_spacing",
        cfg=cfg,
        now_ms=t0,
        hl_quotes={"ETH": _dex_q("hyperliquid", "ETH", "ETH", 100.0, 40.0)},
        lighter_quotes={"ETH": _dex_q("lighter", "ETH", "ETH", 100.0, 0.0)},
        extended_quotes={},
        book_fetcher=bf,
    )
    assert len(r0["state"]["positions"]) == 1
    r1 = crdp.run_cross_dex_paper_tick(
        None,
        state_dir=tmp_path / "xd_zero_spacing",
        cfg=cfg,
        now_ms=t0 + 4 * 3_600_000,
        hl_quotes={"ETH": _dex_q("hyperliquid", "ETH", "ETH", 100.0, -25.0)},
        lighter_quotes={"ETH": _dex_q("lighter", "ETH", "ETH", 100.0, 0.0)},
        extended_quotes={},
        book_fetcher=bf,
    )
    assert len(r1["state"]["positions"]) == 1
    r2 = crdp.run_cross_dex_paper_tick(
        None,
        state_dir=tmp_path / "xd_zero_spacing",
        cfg=cfg,
        now_ms=t0 + 8 * 3_600_000,
        hl_quotes={"ETH": _dex_q("hyperliquid", "ETH", "ETH", 100.0, -25.0)},
        lighter_quotes={"ETH": _dex_q("lighter", "ETH", "ETH", 100.0, 0.0)},
        extended_quotes={},
        book_fetcher=bf,
    )
    assert len(r2["state"]["positions"]) == 0


def test_corrupt_state_json_and_boros_nan_timestamps_recover_cleanly(tmp_path: Path) -> None:
    from hl_quant import hl_autopilot as ap

    t0 = 1_796_000_000_000

    # Boros NaN observed_at_ms, NaN now_ms, and corrupt state.json
    b_dir = tmp_path / "boros_corrupt"
    b_dir.mkdir(parents=True, exist_ok=True)
    (b_dir / "state.json").write_text("{bad_json", encoding="utf-8")
    res_b = bp.run_boros_paper_tick(
        state_dir=b_dir,
        cfg=bp.BorosPaperConfig(),
        now_ms=float("nan"),  # type: ignore[arg-type]
        snapshot={"observed_at_ms": float("nan"), "markets": []},
    )
    assert res_b["status"] == "ok"
    assert res_b["state"]["snapshot_observed_at_ms"] == 0

    # Cross-DEX, CEX-DEX, HIP-3, and Autopilot loaders recover on corrupt & non-dict JSON
    for name, payload in (("corrupt", "{bad"), ("nondict", "[]")):
        xd_dir = tmp_path / f"xd_{name}"
        xd_dir.mkdir(parents=True, exist_ok=True)
        (xd_dir / "state.json").write_text(payload, encoding="utf-8")
        r_xd = crdp.run_cross_dex_paper_tick(
            None,
            state_dir=xd_dir,
            cfg=crdp.CrossDexPaperConfig(),
            now_ms=t0,
            hl_quotes={},
            lighter_quotes={},
            extended_quotes={},
            book_fetcher=lambda _d, _c: ([], []),
        )
        assert r_xd["status"] == "ok"

        cx_dir = tmp_path / f"cx_{name}"
        cx_dir.mkdir(parents=True, exist_ok=True)
        (cx_dir / "state.json").write_text(payload, encoding="utf-8")
        r_cx = cxdp.run_cex_dex_paper_tick(
            state_dir=cx_dir,
            cfg=cxdp.CexDexPaperConfig(),
            now_ms=t0,
            hl_quotes={},
            cex_quotes_by_venue={"okx": {}, "bybit": {}, "binance": {}},
            book_fetcher=lambda _v, _s, _c="": ([], []),
        )
        assert r_cx["status"] == "ok"

        hp_dir = tmp_path / f"hp_{name}"
        hp_dir.mkdir(parents=True, exist_ok=True)
        (hp_dir / "state.json").write_text(payload, encoding="utf-8")
        r_hp = hp.run_hip3_paper_tick(
            None,
            state_dir=hp_dir,
            cfg=hp.Hip3PaperConfig(),
            now_ms=t0,
            markets=[],
            book_fetcher=lambda _c: ([], []),
        )
        assert r_hp["status"] == "ok"

        ap_dir = tmp_path / f"ap_{name}"
        ap_dir.mkdir(parents=True, exist_ok=True)
        (ap_dir / "state.json").write_text(payload, encoding="utf-8")
        ap_st = ap._load_or_init_autopilot_state(ap_dir / "state.json", ap.AutopilotConfig())
        assert isinstance(ap_st, dict)
        assert ap_st["gross_equity_usd"] == pytest.approx(ap.AutopilotConfig().starting_capital_usd)


def test_f11_crossed_l2_book_blocks_all_four_carry_alo_consumers(tmp_path: Path) -> None:
    from hl_quant import hl_spot_perp_arb as spa

    t0 = 1_796_000_000_000
    crossed_eth = ([(2501.0, 100.0)], [(2500.0, 100.0)])
    crossed_mu = ([(101.0, 10_000.0)], [(100.0, 10_000.0)])

    # 1. Spot+Perp Carry
    r_sp = spa.run_spot_perp_paper_tick(
        state_dir=tmp_path / "sp",
        cfg=spa.SpotPerpPaperConfig(
            min_clean_streak=1,
            require_hlp_hurdle=False,
            require_capital_adjusted_hurdle=False,
            enforce_half_life_gate=False,
            enforce_settlement_window=False,
            use_alo_maker_execution=True,
        ),
        now_ms=t0,
        markets=[
            {
                "base_symbol": "ETH",
                "spot_token": "UETH",
                "spot_pair": "@151",
                "spot_mid_px": 2500.5,
                "perp_mark_px": 2500.5,
                "perp_oracle_px": 2500.5,
                "funding_rate_h": 0.40 / (24.0 * 365.0),
                "funding_apr_pct": 40.0,
                "spot_day_vol_usd": 5_000_000.0,
                "perp_day_vol_usd": 50_000_000.0,
                "perp_oi_usd": 10_000_000.0,
                "max_leverage": 20,
                "only_isolated": False,
                "is_proxy_hedge": False,
            }
        ],
        book_fetcher=lambda _k: crossed_eth,
        hlp_summary=(8.0, 1e8),
    )
    assert r_sp["state"]["positions"] == {}
    assert r_sp["state"]["recent_gate_rejections"][-1]["detail"] == "crossed_book"

    # 2. HIP-3 Carry
    r_hip3 = hp.run_hip3_paper_tick(
        state_dir=tmp_path / "hip3",
        cfg=hp.Hip3PaperConfig(min_clean_streak=1, block_off_hours_entries=False),
        now_ms=t0,
        markets=[_hip3_mkt("io", "MU", 100.5, 125.0), _hip3_mkt("xyz", "MU", 100.5, 0.0)],
        book_fetcher=lambda _s: crossed_mu,
    )
    assert r_hip3["state"]["positions"] == {}
    assert r_hip3["gated_stats"]["skipped_alo_safety"] == 1
    assert r_hip3["state"]["recent_gate_rejections"][-1]["reason_raw"] == "alo_safety"
    assert "crossed_book" in r_hip3["state"]["recent_gate_rejections"][-1]["detail"]

    # 3. Cross-DEX Carry
    r_xd = crdp.run_cross_dex_paper_tick(
        None,  # type: ignore[arg-type]
        state_dir=tmp_path / "xd",
        cfg=crdp.CrossDexPaperConfig(min_persistence_ticks=1),
        now_ms=t0,
        hl_quotes={"ETH": _dex_q("hyperliquid", "ETH", "ETH", 2500.5, 125.0)},
        lighter_quotes={"ETH": _dex_q("lighter", "ETH", "ETH", 2500.5, 0.0)},
        extended_quotes={},
        book_fetcher=lambda _d, _s: crossed_eth,
    )
    assert r_xd["state"]["positions"] == {}
    assert r_xd["gated_stats"]["skipped_alo_safety"] == 1
    assert r_xd["state"]["recent_gate_rejections"][-1]["reason_raw"] == "alo_safety"
    assert "crossed_book" in r_xd["state"]["recent_gate_rejections"][-1]["detail"]

    # 4. CEX-DEX Carry
    r_cx = cxdp.run_cex_dex_paper_tick(
        state_dir=tmp_path / "cx",
        cfg=cxdp.CexDexPaperConfig(min_persistence_ticks=1),
        now_ms=t0,
        hl_quotes={"ETH": _dex_q("hyperliquid", "ETH", "ETH", 2500.5, 125.0)},
        cex_quotes_by_venue={
            "okx": {"ETH": _dex_q("okx", "ETH", "ETH-USDT-SWAP", 2500.5, 0.0)},
            "bybit": {},
            "binance": {},
        },
        book_fetcher=lambda _v, _s, _c="": crossed_eth,
    )
    assert r_cx["state"]["positions"] == {}
    assert r_cx["state"]["recent_gate_rejections"][-1]["reason_raw"] == "alo_safety"
    assert "crossed_book" in r_cx["state"]["recent_gate_rejections"][-1]["detail"]


def test_f11_invalid_l2_book_blocks_all_four_carry_alo_consumers(tmp_path: Path) -> None:
    from hl_quant import hl_spot_perp_arb as spa

    t0 = 1_796_000_000_000
    invalid_cases = {
        "nan_bid": (([(float("nan"), 100.0)], [(2500.0, 100.0)]), ([(float("nan"), 10_000.0)], [(100.0, 10_000.0)])),
        "nan_ask": (([(2500.0, 100.0)], [(float("nan"), 100.0)]), ([(100.0, 10_000.0)], [(float("nan"), 10_000.0)])),
        "inf_bid": (([(float("inf"), 100.0)], [(2500.0, 100.0)]), ([(float("inf"), 10_000.0)], [(100.0, 10_000.0)])),
        "neg_bid": (([(-10.0, 100.0)], [(2500.0, 100.0)]), ([(-10.0, 10_000.0)], [(100.0, 10_000.0)])),
        "zero_bid": (([(0.0, 100.0)], [(2500.0, 100.0)]), ([(0.0, 10_000.0)], [(100.0, 10_000.0)])),
        "one_sided": (([], [(2500.0, 100.0)]), ([], [(100.0, 10_000.0)])),
    }

    for name, (bk_eth, bk_mu) in invalid_cases.items():
        case_dir = tmp_path / name
        r_sp = spa.run_spot_perp_paper_tick(
            state_dir=case_dir / "sp",
            cfg=spa.SpotPerpPaperConfig(
                min_clean_streak=1,
                require_hlp_hurdle=False,
                require_capital_adjusted_hurdle=False,
                enforce_half_life_gate=False,
                enforce_settlement_window=False,
                use_alo_maker_execution=True,
            ),
            now_ms=t0,
            markets=[
                {
                    "base_symbol": "ETH",
                    "spot_token": "UETH",
                    "spot_pair": "@151",
                    "spot_mid_px": 2500.5,
                    "perp_mark_px": 2500.5,
                    "perp_oracle_px": 2500.5,
                    "funding_rate_h": 0.40 / (24.0 * 365.0),
                    "funding_apr_pct": 40.0,
                    "spot_day_vol_usd": 5_000_000.0,
                    "perp_day_vol_usd": 50_000_000.0,
                    "perp_oi_usd": 10_000_000.0,
                    "max_leverage": 20,
                    "only_isolated": False,
                    "is_proxy_hedge": False,
                }
            ],
            book_fetcher=lambda _k, b=bk_eth: b,
            hlp_summary=(8.0, 1e8),
        )
        assert r_sp["state"]["positions"] == {}

        r_hip3 = hp.run_hip3_paper_tick(
            None,
            state_dir=case_dir / "hip3",
            cfg=hp.Hip3PaperConfig(min_clean_streak=1, block_off_hours_entries=False),
            now_ms=t0,
            markets=[_hip3_mkt("io", "MU", 100.5, 125.0), _hip3_mkt("xyz", "MU", 100.5, 0.0)],
            book_fetcher=lambda _s, b=bk_mu: b,
        )
        assert r_hip3["state"]["positions"] == {}

        r_xd = crdp.run_cross_dex_paper_tick(
            None,  # type: ignore[arg-type]
            state_dir=case_dir / "xd",
            cfg=crdp.CrossDexPaperConfig(min_persistence_ticks=1),
            now_ms=t0,
            hl_quotes={"ETH": _dex_q("hyperliquid", "ETH", "ETH", 2500.5, 125.0)},
            lighter_quotes={"ETH": _dex_q("lighter", "ETH", "ETH", 2500.5, 0.0)},
            extended_quotes={},
            book_fetcher=lambda _d, _s, b=bk_eth: b,
        )
        assert r_xd["state"]["positions"] == {}

        r_cx = cxdp.run_cex_dex_paper_tick(
            state_dir=case_dir / "cx",
            cfg=cxdp.CexDexPaperConfig(min_persistence_ticks=1),
            now_ms=t0,
            hl_quotes={"ETH": _dex_q("hyperliquid", "ETH", "ETH", 2500.5, 125.0)},
            cex_quotes_by_venue={
                "okx": {"ETH": _dex_q("okx", "ETH", "ETH-USDT-SWAP", 2500.5, 0.0)},
                "bybit": {},
                "binance": {},
            },
            book_fetcher=lambda _v, _s, _c="", b=bk_eth: b,
        )
        assert r_cx["state"]["positions"] == {}

        if name in {"nan_bid", "nan_ask"}:
            assert r_sp["state"]["recent_gate_rejections"][-1]["detail"] == "invalid_book"
            assert "invalid_book" in r_hip3["state"]["recent_gate_rejections"][-1]["detail"]
            assert "invalid_book" in r_xd["state"]["recent_gate_rejections"][-1]["detail"]
            assert "invalid_book" in r_cx["state"]["recent_gate_rejections"][-1]["detail"]


def test_f11_one_sided_and_malformed_books_fail_closed_on_carry_entry_and_exit(tmp_path: Path) -> None:
    from hl_quant import hl_spot_perp_arb as spa

    t0 = 1_796_000_000_000
    bad_books: dict[str, tuple[object, object]] = {
        "one_sided_empty_bid": (([], [(2500.0, 100.0)]), ([], [(100.0, 10_000.0)])),
        "one_sided_empty_ask": (([(2500.0, 100.0)], []), ([(100.0, 10_000.0)], [])),
        "none_bid_side": ((None, [(2500.0, 100.0)]), (None, [(100.0, 10_000.0)])),
        "none_ask_side": (([(2500.0, 100.0)], None), ([(100.0, 10_000.0)], None)),
        "malformed_str": ("malformed", "malformed"),
        "dict_book": ({"bids": [(2500.0, 100.0)], "asks": [(2501.0, 100.0)]}, {"bids": [(100.0, 10_000.0)], "asks": [(100.2, 10_000.0)]}),
        "str_px": (([("bad", 100.0)], [(2500.0, 100.0)]), ([("bad", 10_000.0)], [(100.0, 10_000.0)])),
        "none_px": (([(None, 100.0)], [(2500.0, 100.0)]), ([(None, 10_000.0)], [(100.0, 10_000.0)])),
        "1tuple_lvl": (([100.0], [(2500.0, 100.0)]), ([100.0], [(100.0, 10_000.0)])),
        "bool_px": (([(True, 100.0)], [(2500.0, 100.0)]), ([(True, 10_000.0)], [(100.0, 10_000.0)])),
    }
    valid_eth = _book(2500.5)
    valid_mu = _book(100.5)

    for name, (bad_eth, bad_mu) in bad_books.items():
        case_dir = tmp_path / name

        # 1) Entry paths across all 4 Carry consumers fail closed cleanly without crashing
        r_sp_ent = spa.run_spot_perp_paper_tick(
            state_dir=case_dir / "sp_ent",
            cfg=spa.SpotPerpPaperConfig(
                min_clean_streak=1,
                require_hlp_hurdle=False,
                require_capital_adjusted_hurdle=False,
                enforce_half_life_gate=False,
                enforce_settlement_window=False,
                use_alo_maker_execution=True,
            ),
            now_ms=t0,
            markets=[
                {
                    "base_symbol": "ETH",
                    "spot_token": "UETH",
                    "spot_pair": "@151",
                    "spot_mid_px": 2500.5,
                    "perp_mark_px": 2500.5,
                    "perp_oracle_px": 2500.5,
                    "funding_rate_h": 0.40 / (24.0 * 365.0),
                    "funding_apr_pct": 40.0,
                    "spot_day_vol_usd": 5_000_000.0,
                    "perp_day_vol_usd": 50_000_000.0,
                    "perp_oi_usd": 10_000_000.0,
                    "max_leverage": 20,
                    "only_isolated": False,
                    "is_proxy_hedge": False,
                }
            ],
            book_fetcher=lambda _k, b=bad_eth: b,  # type: ignore[arg-type,return-value]
            hlp_summary=(8.0, 1e8),
        )
        assert r_sp_ent["state"]["positions"] == {}

        r_h3_ent = hp.run_hip3_paper_tick(
            None,
            state_dir=case_dir / "h3_ent",
            cfg=hp.Hip3PaperConfig(min_clean_streak=1, block_off_hours_entries=False),
            now_ms=t0,
            markets=[_hip3_mkt("io", "MU", 100.5, 125.0), _hip3_mkt("xyz", "MU", 100.5, 0.0)],
            book_fetcher=lambda _s, b=bad_mu: b,  # type: ignore[arg-type,return-value]
        )
        assert r_h3_ent["state"]["positions"] == {}

        r_xd_ent = crdp.run_cross_dex_paper_tick(
            None,  # type: ignore[arg-type]
            state_dir=case_dir / "xd_ent",
            cfg=crdp.CrossDexPaperConfig(min_persistence_ticks=1),
            now_ms=t0,
            hl_quotes={"ETH": _dex_q("hyperliquid", "ETH", "ETH", 2500.5, 125.0)},
            lighter_quotes={"ETH": _dex_q("lighter", "ETH", "ETH", 2500.5, 0.0)},
            extended_quotes={},
            book_fetcher=lambda _d, _s, b=bad_eth: b,  # type: ignore[arg-type,return-value]
        )
        assert r_xd_ent["state"]["positions"] == {}

        r_cx_ent = cxdp.run_cex_dex_paper_tick(
            state_dir=case_dir / "cx_ent",
            cfg=cxdp.CexDexPaperConfig(min_persistence_ticks=1),
            now_ms=t0,
            hl_quotes={"ETH": _dex_q("hyperliquid", "ETH", "ETH", 2500.5, 125.0)},
            cex_quotes_by_venue={
                "okx": {"ETH": _dex_q("okx", "ETH", "ETH-USDT-SWAP", 2500.5, 0.0)},
                "bybit": {},
                "binance": {},
            },
            book_fetcher=lambda _v, _s, _c="", b=bad_eth: b,  # type: ignore[arg-type,return-value]
        )
        assert r_cx_ent["state"]["positions"] == {}

        # 2) Exit paths: open cleanly at t0, then hard-flip close on bad_eth / bad_mu -> must NOT emit post_only_safe=True
        h3_dir = case_dir / "h3_exit"
        hp.run_hip3_paper_tick(
            None,
            state_dir=h3_dir,
            cfg=hp.Hip3PaperConfig(min_clean_streak=1, block_off_hours_entries=False),
            now_ms=t0,
            markets=[_hip3_mkt("io", "MU", 100.5, 125.0), _hip3_mkt("xyz", "MU", 100.5, 0.0)],
            book_fetcher=lambda _s: valid_mu,
        )
        r_h3_exit = hp.run_hip3_paper_tick(
            None,
            state_dir=h3_dir,
            cfg=hp.Hip3PaperConfig(min_clean_streak=1, block_off_hours_entries=False),
            now_ms=t0 + 4 * 3_600_000,
            markets=[_hip3_mkt("io", "MU", 100.5, -125.0), _hip3_mkt("xyz", "MU", 100.5, 0.0)],
            book_fetcher=lambda _s, b=bad_mu: b,  # type: ignore[arg-type,return-value]
        )
        h3_close = [t for t in r_h3_exit["trades"] if t["action"] == "CLOSE"][0]
        assert h3_close["post_only_safe"] is False

        xd_dir = case_dir / "xd_exit"
        crdp.run_cross_dex_paper_tick(
            None,  # type: ignore[arg-type]
            state_dir=xd_dir,
            cfg=crdp.CrossDexPaperConfig(min_persistence_ticks=1),
            now_ms=t0,
            hl_quotes={"ETH": _dex_q("hyperliquid", "ETH", "ETH", 2500.5, 125.0)},
            lighter_quotes={"ETH": _dex_q("lighter", "ETH", "ETH", 2500.5, 0.0)},
            extended_quotes={},
            book_fetcher=lambda _d, _s: valid_eth,
        )
        r_xd_exit = crdp.run_cross_dex_paper_tick(
            None,  # type: ignore[arg-type]
            state_dir=xd_dir,
            cfg=crdp.CrossDexPaperConfig(min_persistence_ticks=1),
            now_ms=t0 + 4 * 3_600_000,
            hl_quotes={"ETH": _dex_q("hyperliquid", "ETH", "ETH", 2500.5, -125.0)},
            lighter_quotes={"ETH": _dex_q("lighter", "ETH", "ETH", 2500.5, 0.0)},
            extended_quotes={},
            book_fetcher=lambda _d, _s, b=bad_eth: b,  # type: ignore[arg-type,return-value]
        )
        xd_close = [t for t in r_xd_exit["trades"] if t["action"] == "CLOSE"][0]
        assert xd_close["post_only_safe"] is False

        cx_dir = case_dir / "cx_exit"
        cxdp.run_cex_dex_paper_tick(
            state_dir=cx_dir,
            cfg=cxdp.CexDexPaperConfig(min_persistence_ticks=1),
            now_ms=t0,
            hl_quotes={"ETH": _dex_q("hyperliquid", "ETH", "ETH", 2500.5, 125.0)},
            cex_quotes_by_venue={
                "okx": {"ETH": _dex_q("okx", "ETH", "ETH-USDT-SWAP", 2500.5, 0.0)},
                "bybit": {},
                "binance": {},
            },
            book_fetcher=lambda _v, _s, _c="": valid_eth,
        )
        r_cx_exit = cxdp.run_cex_dex_paper_tick(
            state_dir=cx_dir,
            cfg=cxdp.CexDexPaperConfig(min_persistence_ticks=1),
            now_ms=t0 + 4 * 3_600_000,
            hl_quotes={"ETH": _dex_q("hyperliquid", "ETH", "ETH", 2500.5, -125.0)},
            cex_quotes_by_venue={
                "okx": {"ETH": _dex_q("okx", "ETH", "ETH-USDT-SWAP", 2500.5, 0.0)},
                "bybit": {},
                "binance": {},
            },
            book_fetcher=lambda _v, _s, _c="", b=bad_eth: b,  # type: ignore[arg-type,return-value]
        )
        cx_close = [t for t in r_cx_exit["trades_this_tick"] if t["action"] == "CLOSE"][0]
        assert cx_close["post_only_safe"] is False


@pytest.mark.parametrize("sleeve", ["hip3", "cross_dex", "cex_dex"])
def test_tier5_f7_carry_exit_monotonicity_minus35_vs_minus19(tmp_path: Path, sleeve: str) -> None:
    t0 = 1_796_000_000_000

    def _run(sub: Path, seq: list[float]) -> int | None:
        for k, apr in enumerate(seq):
            ts = t0 + k * 2 * 3_600_000
            if sleeve == "hip3":
                r = hp.run_hip3_paper_tick(
                    state_dir=sub,
                    cfg=hp.Hip3PaperConfig(
                        min_clean_streak=1,
                        block_off_hours_entries=False,
                        min_hold_hours_before_soft_exit=8.0,
                        hard_flip_confirm_ticks=3,
                        ewma_exit_apr_pct=-18.0,
                        exit_cost_bleed_ratio=0.1,
                    ),
                    now_ms=ts,
                    markets=[_hip3_mkt("io", "NVDA", 150.0, apr), _hip3_mkt("xyz", "NVDA", 150.0, 0.0)],
                    book_fetcher=lambda _s: _book(150.0),
                )
            elif sleeve == "cross_dex":
                r = crdp.run_cross_dex_paper_tick(
                    None,  # type: ignore[arg-type]
                    state_dir=sub,
                    cfg=crdp.CrossDexPaperConfig(
                        min_persistence_ticks=1,
                        min_hold_hours_before_soft_exit=12.0,
                        hard_flip_confirm_ticks=2,
                        ewma_exit_apr_pct=-18.0,
                    ),
                    now_ms=ts,
                    hl_quotes={"ETH": _dex_q("hyperliquid", "ETH", "ETH", 2000.0, apr)},
                    lighter_quotes={"ETH": _dex_q("lighter", "ETH", "ETH", 2000.0, 0.0)},
                    extended_quotes={},
                    book_fetcher=lambda _d, _s: _book(2000.0),
                )
            else:
                r = cxdp.run_cex_dex_paper_tick(
                    state_dir=sub,
                    cfg=cxdp.CexDexPaperConfig(
                        min_persistence_ticks=1,
                        min_hold_hours_before_soft_exit=8.0,
                        hard_flip_confirm_ticks=3,
                        ewma_exit_apr_pct=-18.0,
                        exit_cost_bleed_ratio=0.1,
                    ),
                    now_ms=ts,
                    hl_quotes={"ETH": _dex_q("hyperliquid", "ETH", "ETH", 2000.0, apr)},
                    cex_quotes_by_venue={
                        "okx": {"ETH": _dex_q("okx", "ETH", "ETH-USDT-SWAP", 2000.0, 0.0)},
                        "bybit": {},
                        "binance": {},
                    },
                    book_fetcher=lambda _v, _s, _c="": _book(2000.0),
                )
            if k == 0:
                assert len(r["state"]["positions"]) == 1
            elif len(r["state"]["positions"]) == 0:
                return k
        return None

    warmup = [120.0] * 7
    exit_19 = _run(tmp_path / "m19", warmup + [-18.0, -19.0, -19.0, -19.0])
    exit_35 = _run(tmp_path / "m35", warmup + [-18.0, -35.0, -35.0, -35.0])
    assert exit_19 is not None and exit_35 is not None
    assert exit_35 <= exit_19


@pytest.mark.parametrize("use_alo", [False, True])
@pytest.mark.parametrize("nan_mode", ["1lvl_nan", "2lvl_nan_at_0"])
def test_tier5_nan_l2_levels_blocked_in_taker_and_alo_modes(tmp_path: Path, nan_mode: str, use_alo: bool) -> None:
    from hl_quant import hl_spot_perp_arb as spa

    t0 = 1_796_000_000_000
    nan = float("nan")
    good_eth = _book(2500.5)
    good_mu = _book(100.5)
    if nan_mode == "1lvl_nan":
        bad_eth = ([(nan, 100.0)], [(2500.8, 100.0)])
        bad_mu = ([(nan, 10_000.0)], [(100.52, 10_000.0)])
    else:
        bad_eth = ([(nan, 100.0), (2500.0, 100.0)], [(2500.8, 100.0), (2501.2, 100.0)])
        bad_mu = ([(nan, 10_000.0), (100.4, 10_000.0)], [(100.52, 10_000.0), (100.6, 10_000.0)])

    r_sp = spa.run_spot_perp_paper_tick(
        state_dir=tmp_path / "sp",
        cfg=spa.SpotPerpPaperConfig(
            min_clean_streak=1,
            require_hlp_hurdle=False,
            require_capital_adjusted_hurdle=False,
            enforce_half_life_gate=False,
            enforce_settlement_window=False,
            use_alo_maker_execution=use_alo,
        ),
        now_ms=t0,
        markets=[
            {
                "base_symbol": "ETH",
                "spot_token": "UETH",
                "spot_pair": "@151",
                "spot_mid_px": 2500.5,
                "perp_mark_px": 2500.5,
                "perp_oracle_px": 2500.5,
                "funding_rate_h": 0.40 / (24.0 * 365.0),
                "funding_apr_pct": 40.0,
                "spot_day_vol_usd": 5_000_000.0,
                "perp_day_vol_usd": 50_000_000.0,
                "perp_oi_usd": 10_000_000.0,
                "max_leverage": 20,
                "only_isolated": False,
                "is_proxy_hedge": False,
            }
        ],
        book_fetcher=lambda sym: bad_eth if sym == "ETH" else good_eth,
        hlp_summary=(8.0, 1e8),
    )
    assert r_sp["state"]["positions"] == {}

    r_hip3 = hp.run_hip3_paper_tick(
        state_dir=tmp_path / "hip3",
        cfg=hp.Hip3PaperConfig(min_clean_streak=1, block_off_hours_entries=False, use_passive_alo=use_alo, use_taker_fees=not use_alo),
        now_ms=t0,
        markets=[_hip3_mkt("io", "MU", 100.5, 125.0), _hip3_mkt("xyz", "MU", 100.5, 0.0)],
        book_fetcher=lambda sym: bad_mu if sym.startswith("io:") else good_mu,
    )
    assert r_hip3["state"]["positions"] == {}

    r_xd = crdp.run_cross_dex_paper_tick(
        None,  # type: ignore[arg-type]
        state_dir=tmp_path / "xd",
        cfg=crdp.CrossDexPaperConfig(min_persistence_ticks=1, use_passive_alo=use_alo, use_hl_maker_fee=use_alo),
        now_ms=t0,
        hl_quotes={"ETH": _dex_q("hyperliquid", "ETH", "ETH", 2500.5, 125.0)},
        lighter_quotes={"ETH": _dex_q("lighter", "ETH", "ETH", 2500.5, 0.0)},
        extended_quotes={},
        book_fetcher=lambda dex, _s: bad_eth if dex == "hyperliquid" else good_eth,
    )
    assert r_xd["state"]["positions"] == {}

    r_cx = cxdp.run_cex_dex_paper_tick(
        state_dir=tmp_path / "cx",
        cfg=cxdp.CexDexPaperConfig(min_persistence_ticks=1, use_passive_alo=use_alo, use_hl_maker_fee=use_alo),
        now_ms=t0,
        hl_quotes={"ETH": _dex_q("hyperliquid", "ETH", "ETH", 2500.5, 125.0)},
        cex_quotes_by_venue={
            "okx": {"ETH": _dex_q("okx", "ETH", "ETH-USDT-SWAP", 2500.5, 0.0)},
            "bybit": {},
            "binance": {},
        },
        book_fetcher=lambda v, _s, _c="": good_eth if v == "hyperliquid" else bad_eth,
    )
    assert r_cx["state"]["positions"] == {}

    if use_alo:
        assert r_sp["state"]["recent_gate_rejections"][-1]["detail"] == "invalid_book"
        assert "invalid_book" in r_hip3["state"]["recent_gate_rejections"][-1]["detail"]
        assert "invalid_book" in r_xd["state"]["recent_gate_rejections"][-1]["detail"]


def test_tier5_boros_and_cexdex_reject_numpy_bool_coercion() -> None:
    assert bp._f(np.bool_(True), -1.0) == -1.0
    assert bp._opt_f(np.bool_(False)) is None
    assert cxdp._f(True, -1.0) == -1.0
    assert cxdp._f(np.bool_(True), -1.0) == -1.0


def test_r3_2_boros_and_hip3_corrupt_inner_position_fields_nav_guard(tmp_path: Path) -> None:
    import math

    t0 = 1_796_000_000_000
    t1 = t0 + 2 * 3_600_000

    # 1. Boros NAV guard with NaN inner position fields
    b_dir = tmp_path / "boros_r3_2"
    b_cfg = bp.BorosPaperConfig(max_tick_nav_jump_pct=5.0)
    b_snap0 = {
        "observed_at_ms": t0,
        "markets": [
            _make_boros_mkt(
                market_id=1,
                symbol="HL-BTC",
                underlying="BTC",
                days_to_maturity=40.0,
                best_bid=9.0,
                best_ask=10.0,
                floating=35.0,
                mark=10.0,
            ).to_dict()
        ],
    }
    bp.run_boros_paper_tick(state_dir=b_dir, cfg=b_cfg, now_ms=t0, snapshot=b_snap0)
    b_st = json.loads((b_dir / "state.json").read_text(encoding="utf-8"))
    b_st["positions"]["1"]["low_edge_streak"] = float("nan")
    b_st["positions"]["1"]["cum_funding_usd"] = float("nan")
    (b_dir / "state.json").write_text(json.dumps(b_st), encoding="utf-8")

    b_snap1 = {
        "observed_at_ms": t1,
        "markets": [
            _make_boros_mkt(
                market_id=1,
                symbol="HL-BTC",
                underlying="BTC",
                days_to_maturity=39.9,
                best_bid=4999.0,
                best_ask=5000.0,
                floating=35.0,
                mark=5000.0,
            ).to_dict()
        ],
    }
    r_b = bp.run_boros_paper_tick(state_dir=b_dir, cfg=b_cfg, now_ms=t1, snapshot=b_snap1)
    assert r_b["state"]["nav_guard_triggered"] is True
    assert math.isfinite(float(r_b["state"]["equity_usd"]))
    json.dumps(r_b["state"], allow_nan=False)

    # 2. HIP-3 NAV guard with NaN inner position fields
    h_dir = tmp_path / "hip3_r3_2"
    h_cfg = hp.Hip3PaperConfig(min_clean_streak=1, block_off_hours_entries=False, max_tick_nav_jump_pct=5.0)
    hp.run_hip3_paper_tick(
        state_dir=h_dir,
        cfg=h_cfg,
        now_ms=t0,
        markets=[_hip3_mkt("io", "NVDA", 150.0, 60.0), _hip3_mkt("xyz", "NVDA", 150.0, 0.0)],
        book_fetcher=lambda _s: _book(150.0),
    )
    h_st = json.loads((h_dir / "state.json").read_text(encoding="utf-8"))
    h_st["positions"]["NVDA"]["cum_funding_usd"] = float("nan")
    (h_dir / "state.json").write_text(json.dumps(h_st), encoding="utf-8")
    r_h = hp.run_hip3_paper_tick(
        state_dir=h_dir,
        cfg=h_cfg,
        now_ms=t1,
        markets=[_hip3_mkt("io", "NVDA", 150.0, 500_000.0), _hip3_mkt("xyz", "NVDA", 150.0, 0.0)],
        book_fetcher=lambda _s: _book(150.0),
    )
    assert r_h["state"]["nav_guard_triggered"] is True
    assert math.isfinite(float(r_h["state"]["equity_usd"]))
    json.dumps(r_h["state"], allow_nan=False)


def test_pr93_review_carry_exit_honors_failed_alo_safety(tmp_path: Path) -> None:
    """PR #93 review fix: ordinary carry exits defer when ALO is unsafe; protective exits fall back to Ioc taker."""
    t0 = 1_796_000_000_000
    valid_eth = _book(2500.5)
    valid_mu = _book(100.5)
    crossed_eth = ([(2505.0, 100.0)], [(2500.0, 100.0)])
    crossed_mu = ([(101.0, 10_000.0)], [(100.0, 10_000.0)])

    # 1. CEX-DEX: ordinary ewma_exit defers on crossed book; hard_flip falls back to Ioc taker
    cx_dir = tmp_path / "cx"
    cfg_cx = cxdp.CexDexPaperConfig(min_persistence_ticks=1, ewma_exit_apr_pct=-18.0, hard_flip_apr_pct=-20.0, emergency_flip_apr_pct=-50.0)
    cxdp.run_cex_dex_paper_tick(
        state_dir=cx_dir,
        cfg=cfg_cx,
        now_ms=t0,
        hl_quotes={"ETH": _dex_q("hyperliquid", "ETH", "ETH", 2500.5, 125.0)},
        cex_quotes_by_venue={"okx": {"ETH": _dex_q("okx", "ETH", "ETH-USDT-SWAP", 2500.5, 0.0)}, "bybit": {}, "binance": {}},
        book_fetcher=lambda _v, _s, _c="": valid_eth,
    )
    st_cx = json.loads((cx_dir / "state.json").read_text(encoding="utf-8"))
    st_cx["positions"]["ETH"]["ewma_spread_apr_pct"] = -25.0
    (cx_dir / "state.json").write_text(json.dumps(st_cx), encoding="utf-8")
    r_cx_defer = cxdp.run_cex_dex_paper_tick(
        state_dir=cx_dir,
        cfg=cfg_cx,
        now_ms=t0 + 16 * 3_600_000,
        hl_quotes={"ETH": _dex_q("hyperliquid", "ETH", "ETH", 2500.5, -19.0)},
        cex_quotes_by_venue={"okx": {"ETH": _dex_q("okx", "ETH", "ETH-USDT-SWAP", 2500.5, 0.0)}, "bybit": {}, "binance": {}},
        book_fetcher=lambda _v, _s, _c="": crossed_eth,
    )
    assert "ETH" in r_cx_defer["state"]["positions"]
    assert [t for t in r_cx_defer["trades_this_tick"] if t["action"] == "CLOSE"] == []

    r_cx_prot = cxdp.run_cex_dex_paper_tick(
        state_dir=cx_dir,
        cfg=cfg_cx,
        now_ms=t0 + 20 * 3_600_000,
        hl_quotes={"ETH": _dex_q("hyperliquid", "ETH", "ETH", 2500.5, -125.0)},
        cex_quotes_by_venue={"okx": {"ETH": _dex_q("okx", "ETH", "ETH-USDT-SWAP", 2500.5, 0.0)}, "bybit": {}, "binance": {}},
        book_fetcher=lambda _v, _s, _c="": crossed_eth,
    )
    assert "ETH" not in r_cx_prot["state"]["positions"]
    cx_close = [t for t in r_cx_prot["trades_this_tick"] if t["action"] == "CLOSE"][0]
    assert cx_close["execution_tif"] == "Ioc"
    assert cx_close["post_only_safe"] is False

    # 2. Cross-DEX: ordinary ewma_exit defers on crossed book; hard_flip falls back to Ioc taker
    xd_dir = tmp_path / "xd"
    cfg_xd = crdp.CrossDexPaperConfig(min_persistence_ticks=1, ewma_exit_apr_pct=-18.0, hard_flip_apr_pct=-20.0, emergency_flip_apr_pct=-50.0)
    crdp.run_cross_dex_paper_tick(
        None,  # type: ignore[arg-type]
        state_dir=xd_dir,
        cfg=cfg_xd,
        now_ms=t0,
        hl_quotes={"ETH": _dex_q("hyperliquid", "ETH", "ETH", 2500.5, 125.0)},
        lighter_quotes={"ETH": _dex_q("lighter", "ETH", "ETH", 2500.5, 0.0)},
        extended_quotes={},
        book_fetcher=lambda _d, _s: valid_eth,
    )
    st_xd = json.loads((xd_dir / "state.json").read_text(encoding="utf-8"))
    st_xd["positions"]["ETH"]["ewma_spread_apr_pct"] = -25.0
    (xd_dir / "state.json").write_text(json.dumps(st_xd), encoding="utf-8")
    r_xd_defer = crdp.run_cross_dex_paper_tick(
        None,  # type: ignore[arg-type]
        state_dir=xd_dir,
        cfg=cfg_xd,
        now_ms=t0 + 16 * 3_600_000,
        hl_quotes={"ETH": _dex_q("hyperliquid", "ETH", "ETH", 2500.5, -19.0)},
        lighter_quotes={"ETH": _dex_q("lighter", "ETH", "ETH", 2500.5, 0.0)},
        extended_quotes={},
        book_fetcher=lambda _d, _s: crossed_eth,
    )
    assert "ETH" in r_xd_defer["state"]["positions"]
    assert [t for t in r_xd_defer["trades"] if t["action"] == "CLOSE"] == []

    r_xd_prot = crdp.run_cross_dex_paper_tick(
        None,  # type: ignore[arg-type]
        state_dir=xd_dir,
        cfg=cfg_xd,
        now_ms=t0 + 20 * 3_600_000,
        hl_quotes={"ETH": _dex_q("hyperliquid", "ETH", "ETH", 2500.5, -125.0)},
        lighter_quotes={"ETH": _dex_q("lighter", "ETH", "ETH", 2500.5, 0.0)},
        extended_quotes={},
        book_fetcher=lambda _d, _s: crossed_eth,
    )
    assert "ETH" not in r_xd_prot["state"]["positions"]
    xd_close = [t for t in r_xd_prot["trades"] if t["action"] == "CLOSE"][0]
    assert xd_close["execution_tif"] == "Ioc"
    assert xd_close["post_only_safe"] is False

    # 3. HIP-3: ordinary soft apr_decay defers on crossed book; emergency_flip falls back to Ioc taker
    h3_dir = tmp_path / "h3"
    cfg_h3 = hp.Hip3PaperConfig(min_clean_streak=1, block_off_hours_entries=False, exit_confirm_ticks=1)
    hp.run_hip3_paper_tick(
        None,
        state_dir=h3_dir,
        cfg=cfg_h3,
        now_ms=t0,
        markets=[_hip3_mkt("io", "MU", 100.5, 125.0), _hip3_mkt("xyz", "MU", 100.5, 0.0)],
        book_fetcher=lambda _s: valid_mu,
    )
    st_h3 = json.loads((h3_dir / "state.json").read_text(encoding="utf-8"))
    st_h3["positions"]["MU"]["ewma_spread_apr_pct"] = -25.0
    (h3_dir / "state.json").write_text(json.dumps(st_h3), encoding="utf-8")
    r_h3_defer = hp.run_hip3_paper_tick(
        None,
        state_dir=h3_dir,
        cfg=cfg_h3,
        now_ms=t0 + 16 * 3_600_000,
        markets=[_hip3_mkt("io", "MU", 100.5, -19.0), _hip3_mkt("xyz", "MU", 100.5, 0.0)],
        book_fetcher=lambda _s: crossed_mu,
    )
    assert "MU" in r_h3_defer["state"]["positions"]
    assert [t for t in r_h3_defer["trades"] if t["action"] == "CLOSE"] == []

    r_h3_prot = hp.run_hip3_paper_tick(
        None,
        state_dir=h3_dir,
        cfg=cfg_h3,
        now_ms=t0 + 20 * 3_600_000,
        markets=[_hip3_mkt("io", "MU", 100.5, -125.0), _hip3_mkt("xyz", "MU", 100.5, 0.0)],
        book_fetcher=lambda _s: crossed_mu,
    )
    assert "MU" not in r_h3_prot["state"]["positions"]
    h3_close = [t for t in r_h3_prot["trades"] if t["action"] == "CLOSE"][0]
    assert h3_close["execution_tif"] == "Ioc"
    assert h3_close["post_only_safe"] is False






