from __future__ import annotations

import inspect
import json
from datetime import datetime, timezone
from dataclasses import replace
from pathlib import Path

import httpx

import scripts.analytics.run_hl_boros_paper_tick as run_boros_cli
import scripts.analytics.run_hl_cex_dex_paper_tick as run_cex_dex_cli
import scripts.analytics.run_hl_hip3_paper_tick as run_hip3_cli
import scripts.analytics.run_hl_micro_alpha_paper_tick as run_micro_cli
import scripts.analytics.run_hl_stat_arb_paper_tick as run_stat_arb_cli
from hl_quant import cross_dex_scanner as cds
from hl_quant import hl_boros_paper as bp
from hl_quant import hl_cex_dex_paper as cdx
from hl_quant import hl_cross_dex_paper as xdex
from hl_quant import hl_hip3_builder_arb as hip3
from hl_quant import hl_hip3_paper as hp
from hl_quant import hl_micro_alpha_paper as mapaper
from hl_quant import hl_stat_arb_paper as sap
from hl_quant.hl_telemetry_diagnostics import normalize_gate_reason


def _flat_book(
    mid: float, spread_bps: float = 4.0, depth_usd: float = 200_000.0
) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
    half = mid * (spread_bps / 2.0) / 1e4
    sz = depth_usd / max(mid, 1e-6)
    return [(round(mid - half, 6), round(sz, 4))], [(round(mid + half, 6), round(sz, 4))]


def _ts_utc(year: int, month: int, day: int, hour: int, minute: int = 0) -> int:
    return int(datetime(year, month, day, hour, minute, tzinfo=timezone.utc).timestamp() * 1000)


# ---------------------------------------------------------------------------
# 1. cex_dex_paper: ewma_24h_apr_at_entry, signal_source, EWMA ratio guard, INV-04
# ---------------------------------------------------------------------------


def test_cex_dex_signal_source_ewma_guard_and_sanitize_underwater_streak(tmp_path: Path) -> None:
    cfg = cdx.CexDexPaperConfig()
    assert cfg.require_ewma_6h_spot_ratio == 0.0
    sanitized = cdx._sanitize_cex_dex_position(
        {
            "coin": "ETH",
            "underwater_roe_streak": {"n": 2, "first_ms": 1_000, "last_inc_ms": 2_000},
        },
        cfg,
    )
    assert sanitized["underwater_roe_streak"] == {"n": 2, "first_ms": 1_000, "last_inc_ms": 2_000}

    sig = inspect.signature(run_cex_dex_cli.main)
    assert sig.parameters["require_ewma_6h_spot_ratio"].default.default == 0.0
    assert sig.parameters["child_clip_usd"].default.default == 1_750.0

    # Seed warmed EWMA for ETH@binance (35% -> 40% spot) and cold/low EWMA for MEME@binance (10% -> 100% spot spike)
    d = tmp_path / "cex_dex"
    d.mkdir(parents=True, exist_ok=True)
    t0 = _ts_utc(2026, 12, 1, 10, 0)
    (d / "state.json").write_text(
        json.dumps(
            {
                "starting_capital_usd": 100_000.0,
                "free_cash_usd": 100_000.0,
                "equity_usd": 100_000.0,
                "hwm_equity_usd": 100_000.0,
                "last_tick_ms": t0 - 3_600_000,
                "positions": {},
                "spread_streaks": {
                    "ETH@binance:short_hl": {"n": 3, "first_ms": t0 - 14_400_000, "last_inc_ms": t0 - 3_600_000},
                    "MEME@binance:short_hl": {"n": 3, "first_ms": t0 - 14_400_000, "last_inc_ms": t0 - 3_600_000},
                },
                "ewma_apr_by_key": {
                    "ETH@binance:short_hl": 75.0,
                    "MEME@binance:short_hl": 10.0,
                },
            }
        ),
        encoding="utf-8",
    )

    hl_q = {
        "ETH": cds.DexMarketQuote(
            dex="hyperliquid",
            coin="ETH",
            raw_symbol="ETH",
            mark_px=3000.0,
            funding_rate_h=80.0 / (cds.HOURS_PER_YEAR * 100.0),
            funding_apr_pct=80.0,
            day_vol_usd=50_000_000.0,
            oi_usd=50_000_000.0,
            spread_bps=2.0,
        ),
        "MEME": cds.DexMarketQuote(
            dex="hyperliquid",
            coin="MEME",
            raw_symbol="MEME",
            mark_px=1.0,
            funding_rate_h=100.0 / (cds.HOURS_PER_YEAR * 100.0),
            funding_apr_pct=100.0,
            day_vol_usd=20_000_000.0,
            oi_usd=20_000_000.0,
            spread_bps=2.0,
        ),
    }
    bn_q = {
        "ETH": cds.DexMarketQuote(
            dex="binance",
            coin="ETH",
            raw_symbol="ETHUSDT",
            mark_px=2999.0,  # +3.3 bps (< 8.0 bps fast-track threshold) so ETH uses warmed EWMA
            funding_rate_h=0.0,
            funding_apr_pct=0.0,
            day_vol_usd=80_000_000.0,
            oi_usd=80_000_000.0,
            spread_bps=2.0,
        ),
        "MEME": cds.DexMarketQuote(
            dex="binance",
            coin="MEME",
            raw_symbol="MEMEUSDT",
            mark_px=0.999,  # +10 bps favorable basis so fast_track_ok would trigger without ratio guard
            funding_rate_h=0.0,
            funding_apr_pct=0.0,
            day_vol_usd=20_000_000.0,
            oi_usd=20_000_000.0,
            spread_bps=2.0,
        ),
    }
    run_cfg = cdx.CexDexPaperConfig(
        entry_apr_pct=22.0,
        min_persistence_ticks=2,
        enable_positive_basis_fast_track=True,
        require_ewma_6h_spot_ratio=0.70,
        use_passive_alo=False,
        use_hl_maker_fee=False,
        min_half_life_to_breakeven_ratio=0.0,
        max_payback_hours=48.0,
    )
    with httpx.Client() as cli:
        r1 = cdx.run_cex_dex_paper_tick(
            cli,
            state_dir=d,
            cfg=run_cfg,
            now_ms=t0,
            hl_quotes=hl_q,
            cex_quotes_by_venue={"binance": bn_q},
            book_fetcher=lambda v, sym, coin="": _flat_book(
                (2999.0 if v == "binance" else 3000.0) if (coin or sym.replace("USDT", "")) == "ETH" else (0.999 if v == "binance" else 1.0),
                spread_bps=2.0,
            ),
        )
    # MEME raw 1h spike (EWMA ~41.5% < 0.70 * 100%) MUST be blocked by ewma_gate despite fast_track_ok
    assert "MEME" not in r1["state"]["positions"]
    assert r1["state"]["gate_rejections"].get("ewma_gate", 0) >= 1
    assert "ETH" in r1["state"]["positions"], f"gate_rejections={r1['state'].get('gate_rejections')}"
    eth_pos = r1["state"]["positions"]["ETH"]
    assert eth_pos["signal_source"] == "ewma_24h_funding"
    assert eth_pos["ewma_24h_apr_at_entry"] > 35.0
    open_rows = [t for t in r1["trades_this_tick"] if t.get("action") == "OPEN" and t.get("coin") == "ETH"]
    assert len(open_rows) == 1
    assert open_rows[0]["signal_source"] == "ewma_24h_funding"
    assert open_rows[0]["ewma_24h_apr_at_entry"] == eth_pos["ewma_24h_apr_at_entry"]

    # Now close ETH via emergency flip and verify CLOSE trade_row preserves ewma_24h_apr_at_entry & signal_source
    hl_q_flip = dict(hl_q)
    hl_q_flip["ETH"] = cds.DexMarketQuote(
        dex="hyperliquid",
        coin="ETH",
        raw_symbol="ETH",
        mark_px=3000.0,
        funding_rate_h=-60.0 / (cds.HOURS_PER_YEAR * 100.0),
        funding_apr_pct=-60.0,
        day_vol_usd=50_000_000.0,
        oi_usd=50_000_000.0,
        spread_bps=2.0,
    )
    with httpx.Client() as cli:
        r2 = cdx.run_cex_dex_paper_tick(
            cli,
            state_dir=d,
            cfg=run_cfg,
            now_ms=t0 + 3_600_000,
            hl_quotes=hl_q_flip,
            cex_quotes_by_venue={"binance": bn_q},
            book_fetcher=lambda v, sym, coin="": _flat_book(
                (2999.0 if v == "binance" else 3000.0) if (coin or sym.replace("USDT", "")) == "ETH" else (0.999 if v == "binance" else 1.0),
                spread_bps=2.0,
            ),
        )
    close_rows = [t for t in r2["trades_this_tick"] if t.get("action") == "CLOSE" and t.get("coin") == "ETH"]
    assert len(close_rows) == 1
    assert close_rows[0]["signal_source"] == "ewma_24h_funding"
    assert close_rows[0]["ewma_24h_apr_at_entry"] == eth_pos["ewma_24h_apr_at_entry"]


def test_cex_dex_and_cross_dex_paid_back_underwater_roe_rotates_without_14d_shortfall_trap(tmp_path: Path) -> None:
    t0 = _ts_utc(2026, 12, 1, 0, 0)
    t_now = t0 + 20 * 3_600_000
    # ETH at ~4.34% ROE vs 6.81% Tier-0 benchmark (gap = 2.47% > 0.5%):
    # 14d shortfall on $8k locked = 2.47% * (14/365) * 8000 = $7.58 < 1.5 * $8.00 = $12.00
    # When paid_back_now=True, it MUST rotate out; when paid_back_now=False, it MUST stay protected by INV-06!
    for paid_back, expect_exit in ((True, True), (False, False)):
        d_cdx = tmp_path / f"cdx_{paid_back}"
        d_cdx.mkdir(parents=True, exist_ok=True)
        (d_cdx / "state.json").write_text(
            json.dumps(
                {
                    "starting_capital_usd": 100_000.0,
                    "free_cash_usd": 92_000.0,
                    "equity_usd": 100_000.0,
                    "hwm_equity_usd": 100_000.0,
                    "last_tick_ms": t_now - 3_600_000,
                    "positions": {
                        "ETH": {
                            "coin": "ETH",
                            "cex_venue": "binance",
                            "cex_raw_symbol": "ETHUSDT",
                            "direction": "short_hl_long_binance",
                            "hl_sign": -1.0,
                            "leg_notional_usd": 8_000.0,
                            "hl_notional_usd": 8_000.0,
                            "cex_notional_usd": 8_000.0,
                            "hl_margin_usd": 4_000.0,
                            "cex_margin_usd": 4_000.0,
                            "margin_locked_usd": 8_000.0,
                            "per_leg_leverage": 2.0,
                            "last_hl_px": 3000.0,
                            "last_cex_px": 3000.0,
                            "entry_spread_apr_pct": 25.0,
                            "live_spread_apr_pct": 4.34,
                            "ewma_spread_apr_pct": 4.34,
                            "cum_cost_usd": 8.0,
                            "cum_funding_usd": 25.0 if paid_back else 2.0,
                            "cum_basis_mtm_usd": 0.0,
                            "payback_achieved": paid_back,
                            "hours_held": 19.0,
                            "opened_ms": t0,
                            "last_accrual_ms": t_now - 3_600_000,
                        }
                    },
                }
            ),
            encoding="utf-8",
        )
        hl_q = {
            "ETH": cds.DexMarketQuote(
                dex="hyperliquid",
                coin="ETH",
                raw_symbol="ETH",
                mark_px=3000.0,
                funding_rate_h=4.34 / (cds.HOURS_PER_YEAR * 100.0),
                funding_apr_pct=4.34,
                day_vol_usd=50_000_000.0,
                oi_usd=50_000_000.0,
                spread_bps=4.0,
            )
        }
        bn_q = {
            "ETH": cds.DexMarketQuote(
                dex="binance",
                coin="ETH",
                raw_symbol="ETHUSDT",
                mark_px=3000.0,
                funding_rate_h=0.0,
                funding_apr_pct=0.0,
                day_vol_usd=50_000_000.0,
                oi_usd=50_000_000.0,
                spread_bps=4.0,
            )
        }
        cfg_cdx = cdx.CexDexPaperConfig(
            enable_underwater_roe_exit=True,
            underwater_roe_exit_min_hold_hours=12.0,
            underwater_roe_exit_gap_apr_pct=0.5,
            underwater_roe_exit_cost_mult=1.5,
            reserve_benchmark_apr_pct=6.81,
            use_passive_alo=False,
            use_hl_maker_fee=False,
            exit_confirm_ticks=1,
            enforce_cex_settlement_clock=False,
        )
        with httpx.Client() as cli:
            res_cdx = cdx.run_cex_dex_paper_tick(
                cli,
                state_dir=d_cdx,
                cfg=cfg_cdx,
                now_ms=t_now,
                hl_quotes=hl_q,
                cex_quotes_by_venue={"binance": bn_q},
                book_fetcher=lambda _v, _s, _c="": _flat_book(3000.0, spread_bps=4.0),
                exit_only=True,
            )
        if expect_exit:
            assert "ETH" not in res_cdx["state"]["positions"]
            assert any("underwater_roe_exit" in str(t.get("reason") or "") for t in res_cdx["trades_this_tick"])
        else:
            assert "ETH" in res_cdx["state"]["positions"]

        # Same check for cross_dex_paper
        d_xdx = tmp_path / f"xdx_{paid_back}"
        d_xdx.mkdir(parents=True, exist_ok=True)
        (d_xdx / "state.json").write_text(
            json.dumps(
                {
                    "starting_capital_usd": 100_000.0,
                    "free_cash_usd": 92_000.0,
                    "equity_usd": 100_000.0,
                    "hwm_equity_usd": 100_000.0,
                    "last_tick_ms": t_now - 3_600_000,
                    "positions": {
                        "ETH": {
                            "coin": "ETH",
                            "direction": "short_hl_long_lighter",
                            "hl_sign": -1.0,
                            "leg_notional_usd": 8_000.0,
                            "hl_notional_usd": 8_000.0,
                            "lighter_notional_usd": 8_000.0,
                            "hl_margin_usd": 4_000.0,
                            "lighter_margin_usd": 4_000.0,
                            "margin_locked_usd": 8_000.0,
                            "per_leg_leverage": 2.0,
                            "last_hl_px": 3000.0,
                            "last_lighter_px": 3000.0,
                            "entry_spread_apr_pct": 25.0,
                            "live_spread_apr_pct": 4.34,
                            "ewma_spread_apr_pct": 4.34,
                            "cum_cost_usd": 8.0,
                            "cum_funding_usd": 25.0 if paid_back else 2.0,
                            "cum_basis_mtm_usd": 0.0,
                            "payback_achieved": paid_back,
                            "hours_held": 19.0,
                            "opened_ms": t0,
                            "last_accrual_ms": t_now - 3_600_000,
                        }
                    },
                }
            ),
            encoding="utf-8",
        )
        lt_q = {
            "ETH": cds.DexMarketQuote(
                dex="lighter",
                coin="ETH",
                raw_symbol="ETH",
                mark_px=3000.0,
                funding_rate_h=0.0,
                funding_apr_pct=0.0,
                day_vol_usd=50_000_000.0,
                oi_usd=50_000_000.0,
                spread_bps=4.0,
            )
        }
        cfg_xdx = xdex.CrossDexPaperConfig(
            enable_underwater_roe_exit=True,
            underwater_roe_exit_min_hold_hours=12.0,
            underwater_roe_exit_gap_apr_pct=0.5,
            underwater_roe_exit_cost_mult=3.0,
            reserve_benchmark_apr_pct=6.81,
            use_passive_alo=False,
            use_hl_maker_fee=False,
            exit_confirm_ticks=1,
        )
        with httpx.Client() as cli:
            res_xdx = xdex.run_cross_dex_paper_tick(
                cli,
                state_dir=d_xdx,
                cfg=cfg_xdx,
                now_ms=t_now,
                hl_quotes=hl_q,
                lighter_quotes=lt_q,
                book_fetcher=lambda _v, _s, _c="": _flat_book(3000.0, spread_bps=4.0),
                exit_only=True,
            )
        if expect_exit:
            assert "ETH" not in res_xdx["state"]["positions"]
            assert any("underwater_roe_exit" in str(t.get("reason") or "") for t in res_xdx["trades"])
        else:
            assert "ETH" in res_xdx["state"]["positions"]


# ---------------------------------------------------------------------------
# 2. hip3_paper weekend 0.35x allowance & boros_paper concave child slicing
# ---------------------------------------------------------------------------


def test_hip3_conditional_weekend_035x_entry(tmp_path: Path) -> None:
    sig = inspect.signature(run_hip3_cli.main)
    assert sig.parameters["allow_weekend_extreme_carry_entries"].default.default is False
    assert sig.parameters["weekend_slot_scale"].default.default == 0.35
    assert sig.parameters["child_clip_usd"].default.default == 1_750.0

    # Saturday 14:00 UTC -> US_WEEKEND
    t_wknd = _ts_utc(2026, 12, 5, 14, 0)
    assert hip3.classify_ny_tradfi_session(t_wknd) == "US_WEEKEND"

    m_short = hip3.Hip3BuilderMarket(
        dex="xyz",
        dex_full_name="xyz",
        full_symbol="xyz:NVDA",
        base_symbol="NVDA",
        mark_px=130.05,
        oracle_px=130.0,
        basis_vs_oracle_bps=3.8,
        funding_rate_h=150.0 / (cds.HOURS_PER_YEAR * 100.0),
        funding_apr_pct=150.0,
        day_vol_usd=20_000_000.0,
        oi_usd=10_000_000.0,
        only_isolated=False,
        max_leverage=10,
        growth_mode=True,
        est_taker_fee_bps=1.0,
        est_maker_fee_bps=0.3,
    )
    m_long = hip3.Hip3BuilderMarket(
        dex="io",
        dex_full_name="io",
        full_symbol="io:NVDA",
        base_symbol="NVDA",
        mark_px=130.0,
        oracle_px=130.052,  # 4.0 bps oracle divergence (< 8.0 bps)
        basis_vs_oracle_bps=-4.0,
        funding_rate_h=10.0 / (cds.HOURS_PER_YEAR * 100.0),
        funding_apr_pct=10.0,
        day_vol_usd=20_000_000.0,
        oi_usd=10_000_000.0,
        only_isolated=False,
        max_leverage=10,
        growth_mode=True,
        est_taker_fee_bps=1.0,
        est_maker_fee_bps=0.3,
    )
    key = "NVDA:xyz:NVDA->io:NVDA"
    d = tmp_path / "hip3"
    d.mkdir(parents=True, exist_ok=True)
    # Seed 6.5h persistence + warmed EWMA
    (d / "state.json").write_text(
        json.dumps(
            {
                "starting_capital_usd": 100_000.0,
                "free_cash_usd": 100_000.0,
                "equity_usd": 100_000.0,
                "hwm_equity_usd": 100_000.0,
                "last_tick_ms": t_wknd - 3_600_000,
                "positions": {},
                "clean_streaks": {
                    key: {"n": 3, "first_ms": t_wknd - int(6.5 * 3_600_000), "last_inc_ms": t_wknd - 3_600_000}
                },
                "apr_history_by_key": {
                    key: [
                        [t_wknd - int(6.5 * 3_600_000), 130.0],
                        [t_wknd - int(3.5 * 3_600_000), 138.0],
                        [t_wknd - int(1.5 * 3_600_000), 145.0],
                    ]
                },
                "ewma_apr_by_key": {key: 140.0},
            }
        ),
        encoding="utf-8",
    )
    cfg = hp.Hip3PaperConfig(
        slot_notional_usd=10_000.0,
        block_off_hours_entries=True,
        allow_weekend_extreme_carry_entries=True,
        weekend_slot_scale=0.35,
        weekend_max_oracle_div_bps=8.0,
        weekend_min_persistent_spread_apr_pct=120.0,
        weekend_min_persistence_hours=6.0,
        min_clean_streak=3,
        use_passive_alo=False,
        use_taker_fees=False,
        min_half_life_to_breakeven_ratio=0.0,
        max_payback_hours=48.0,
    )
    with httpx.Client() as cli:
        res = hp.run_hip3_paper_tick(
            cli,
            state_dir=d,
            cfg=cfg,
            now_ms=t_wknd,
            markets=[m_short, m_long],
            book_fetcher=lambda s: _flat_book(130.05 if s == "xyz:NVDA" else 130.0, spread_bps=2.0),
        )
    assert "NVDA" in res["state"]["positions"], f"gated={res.get('gated_stats')}"
    assert res["state"]["positions"]["NVDA"]["leg_notional_usd"] == 3_500.0

    # Verify strict rejection when oracle_divergence_bps >= 8.0
    m_long_bad = replace(m_long, oracle_px=130.104)  # ~8.0 bps
    d2 = tmp_path / "hip3_bad_ora"
    d2.mkdir(parents=True, exist_ok=True)
    st2 = json.loads((d / "state.json").read_text())
    st2["positions"] = {}
    (d2 / "state.json").write_text(json.dumps(st2), encoding="utf-8")
    with httpx.Client() as cli:
        res_bad = hp.run_hip3_paper_tick(
            cli,
            state_dir=d2,
            cfg=cfg,
            now_ms=t_wknd,
            markets=[m_short, m_long_bad],
            book_fetcher=lambda _s: _flat_book(130.0, spread_bps=2.0),
        )
    assert res_bad["state"]["positions"] == {}

    # Verify strict rejection when prior apr_history_by_key was ordinary 30% carry (not >120% for 6h)
    d3 = tmp_path / "hip3_spike_only"
    d3.mkdir(parents=True, exist_ok=True)
    st3 = json.loads((d / "state.json").read_text())
    st3["positions"] = {}
    st3["apr_history_by_key"] = {
        key: [
            [t_wknd - int(7.0 * 3_600_000), 30.0],
            [t_wknd - 3_600_000, 32.0],
        ]
    }
    (d3 / "state.json").write_text(json.dumps(st3), encoding="utf-8")
    with httpx.Client() as cli:
        res_spike = hp.run_hip3_paper_tick(
            cli,
            state_dir=d3,
            cfg=cfg,
            now_ms=t_wknd,
            markets=[m_short, m_long],
            book_fetcher=lambda _s: _flat_book(130.0, spread_bps=2.0),
        )
    assert res_spike["state"]["positions"] == {}


def test_boros_vwap_entry_preserves_zero_book_charge_with_child_slicing() -> None:
    """When used_l2_vwap_entry=True, entry_book_bps must stay 0.0 even with taker + child_clip_usd > 0."""
    mkt = {
        "days_to_maturity": 365.0,
        "l2_half_spread_apr_pct": 1.0,
        "taker_fee_bps": 10.0,
        "used_l2_vwap_entry": True,
    }
    cfg = bp.BorosPaperConfig(
        use_market_cost_model=True,
        use_maker_entry_order=False,
        use_limit_exit_order=True,
        child_clip_usd=5_000.0,
        slot_notional_usd=25_000.0,
        include_perp_hedge_cost=False,
    )
    _, entry_bps, _, _, _ = bp._effective_boros_cost_bps(
        365.0, cfg, mkt=mkt, used_l2_vwap_entry=True, total_notional_usd=25_000.0
    )
    assert abs(entry_bps - 10.0) < 1e-4


def test_boros_concave_child_slicing_and_cli_default() -> None:
    sig = inspect.signature(run_boros_cli.main)
    assert sig.parameters["child_clip_usd"].default.default == 0.0

    base_imp = 4.0
    total_ntl = 10_000.0
    clip = 2_500.0
    sliced_imp = bp._concave_child_sliced_impact_bps(base_imp, total_ntl, clip)
    naive_sqrt_imp = base_imp * ((clip / total_ntl) ** 0.5)
    assert sliced_imp > naive_sqrt_imp  # residual inter-clip impact decay included
    assert sliced_imp < base_imp  # concave slicing reduces impact below full-slot hit
    # Never zero-impact top-of-book even when base_impact_bps == 0
    assert bp._concave_child_sliced_impact_bps(0.0, total_ntl, clip) > 0.0

    cfg_zero = bp.BorosPaperConfig(
        slot_notional_usd=10_000.0,
        scale_boros_fee_by_ttm=True,
        use_maker_entry_order=False,
        child_clip_usd=0.0,
    )
    cfg_sliced = bp.BorosPaperConfig(
        slot_notional_usd=10_000.0,
        scale_boros_fee_by_ttm=True,
        use_maker_entry_order=False,
        child_clip_usd=2_500.0,
    )
    rt_zero, ent_zero, _, _, _ = bp._effective_boros_cost_bps(30.0, cfg_zero, total_notional_usd=10_000.0)
    rt_sl, ent_sl, _, _, _ = bp._effective_boros_cost_bps(30.0, cfg_sliced, total_notional_usd=10_000.0)
    assert 0.0 < ent_sl < ent_zero
    assert rt_sl < rt_zero


# ---------------------------------------------------------------------------
# 3. micro_alpha_paper: clip-scaled OI gate ($1.5M floor, 0.25% OI cap, <=5 bps slip)
# ---------------------------------------------------------------------------


def test_micro_alpha_clip_scaled_oi_gate(tmp_path: Path) -> None:
    assert mapaper.MicroAlphaPaperConfig().settlement_min_oi_usd == 10_000_000.0
    sig = inspect.signature(run_micro_cli.main)
    assert sig.parameters["enable_oi_scaled_clip_gate"].default.default is False

    t_settle = _ts_utc(2026, 12, 1, 10, 0)
    t_now = t_settle - 30_000  # 30s before :00 settlement
    micro_rows = [
        {
            "coin": "MIDCAP",
            "mark_px": 2.0,
            "open_interest_usd": 2_000_000.0,
            "funding_hourly_bps": 12.0,
            "net_capture_1m_bps": 10.0,
            "net_capture_5m_bps": 12.0,
            "residual_vol_18m_bps": 10.0,
            "observed_at_ms": t_now - 5_000,
            "bbo_spread_bps": 3.0,
        },
        {
            "coin": "WIDESLIP",
            "mark_px": 2.0,
            "open_interest_usd": 2_000_000.0,
            "funding_hourly_bps": 15.0,
            "net_capture_1m_bps": 10.0,
            "net_capture_5m_bps": 12.0,
            "residual_vol_18m_bps": 10.0,
            "observed_at_ms": t_now - 5_000,
            "bbo_spread_bps": 6.5,  # > 5.0 bps max slippage
        },
    ]
    cfg = mapaper.MicroAlphaPaperConfig(
        settlement_slot_notional_usd=20_000.0,
        settlement_beta_hedge=False,
        settlement_enable_residual_vol_sizing=False,
        enable_economic_spread_gate=False,
        enable_oi_scaled_clip_gate=True,
        settlement_oi_scaled_min_oi_usd=1_500_000.0,
        settlement_max_clip_oi_share=0.0025,
        settlement_oi_scaled_max_slippage_bps=5.0,
    )
    res = mapaper.run_micro_alpha_paper_tick(
        state_dir=tmp_path / "micro_alpha",
        cfg=cfg,
        now_ms=t_now,
        live_funding_micro_rows=micro_rows,
        live_marks={"MIDCAP": 2.0, "WIDESLIP": 2.0},
        live_funding_hourly_bps={"MIDCAP": 12.0, "WIDESLIP": 15.0},
        live_oi_usd={"MIDCAP": 2_000_000.0, "WIDESLIP": 2_000_000.0},
        live_bbo_spread_bps={"MIDCAP": 3.0, "WIDESLIP": 6.5},
    )
    s_pos = res["state"]["settlement_positions"]
    assert "MIDCAP" in s_pos
    assert "WIDESLIP" not in s_pos
    # Capped at 2_000_000 * 0.0025 = $5,000
    assert s_pos["MIDCAP"]["notional_usd"] == 5_000.0


# ---------------------------------------------------------------------------
# 4. stat_arb_paper: --min-cash-buffer-share CLI & blacklisted_pair gate reason
# ---------------------------------------------------------------------------


def test_stat_arb_cash_buffer_cli_and_blacklisted_pair_reason(tmp_path: Path) -> None:
    sig = inspect.signature(run_stat_arb_cli.main)
    assert sig.parameters["min_cash_buffer_share"].default.default == 0.10
    assert sig.parameters["treasury_margin_buffer_share"].default.default == 0.10

    assert normalize_gate_reason("blacklisted_pair") == "cooldown"

    t0 = _ts_utc(2026, 12, 1, 0, 0)
    # Build cointegrated spread with large z-score on HYPE/SOL (blacklisted)
    s_a = [100.0 + (i % 3) * 0.2 for i in range(99)] + [120.0]
    s_b = [100.0] * 100
    cfg = sap.StatArbPaperConfig(
        blacklisted_pairs=("HYPE/SOL",),
        extra_pairs=(),
        entry_z=1.5,
        require_z_hook_confirmation=False,
        enable_breakout_divergence_filter=False,
        enable_cointegration_break_exit=False,
    )
    res = sap.run_stat_arb_paper_tick(
        state_dir=tmp_path / "stat_arb",
        cfg=cfg,
        now_ms=t0,
        pairs=(("HYPE", "SOL"),),
        candle_closes={"HYPE": s_a, "SOL": s_b},
        live_marks={"HYPE": 120.0, "SOL": 100.0},
    )
    assert res["state"]["positions"] == {}
    # blacklisted_pair maps via normalize_gate_reason -> "cooldown" (instead of opaque "other")
    assert res["state"]["gate_rejections"].get("cooldown", 0) >= 1
    assert "other" not in res["state"]["gate_rejections"]
