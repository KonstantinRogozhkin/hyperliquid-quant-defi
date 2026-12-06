"""Tier 5 Adversarial & Stress E2E Suite (Challenger Round 1 Remediations + Cross-Engine Invariants).

Covers all 8 Round 1 adversarial findings end-to-end across public entrypoints:
1. Finding 1: F7 Carry exit hysteresis monotonicity (forward & reverse) + proxy_basis_break non-shadowing.
2. Finding 2: Non-finite (NaN / ±Inf) mark & funding NAV guard protection & equity/margin conservation.
3. Finding 3: Persisted JSON state hardening against NaN / Infinity / malformed numeric fields.
4. Finding 4: Non-finite L2 book levels rejected in both Taker & ALO modes while preserving ALO `invalid_book` logs.
5. Finding 5: HyperEVM RPC URL rejection of embedded userinfo credentials.
6. Finding 6: Passive execution quote `side="sell"` rounding & disproportionate tick-floor safety.
7. Finding 7: `np.bool_`/Python `bool` rejection, `-inf` sigma halt without echo, zero `Pandas4Warning`.
8. Finding 8: `detect_coin_stop_loss_and_cooldowns` handling of `NaN` `unrealizedPnl`.
Plus cross-engine partial-deleverage cash conservation (`raw_freed < 0` in `hl_spot_perp_arb`).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any
import warnings

import numpy as np
import pandas as pd
import pytest

from hl_quant import cross_dex_scanner as cds
from hl_quant import hl_analytics_risk as har
from hl_quant import hl_autopilot as ap
from hl_quant import hl_boros_paper as bp
from hl_quant import hl_cex_dex_paper as cdx
from hl_quant import hl_cross_dex_paper as xdx
from hl_quant import hl_hip3_builder_arb as hip3_arb
from hl_quant import hl_hip3_paper as hp
from hl_quant import hl_hyperevm_defi as evm
from hl_quant import hl_micro_alpha_paper as ma
from hl_quant import hl_mm_avellaneda_stoikov as mm
from hl_quant import hl_spot_perp_arb as spa
from hl_quant import hl_stat_arb_paper as sa
from hl_quant import hl_testnet_executor as te
from hl_quant import paper_tracker as pt
from tests.e2e_yield import helpers as h


def _l2(px: float, *, spread_bps: float = 2.0, sz: float = 10_000.0) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
    half = px * (spread_bps * 0.5 * 1e-4)
    return [(round(px - half, 6), sz)], [(round(px + half, 6), sz)]


def _assert_no_nonfinite_json(state: dict[str, Any]) -> None:
    json.dumps(state, allow_nan=False)


def _hip3_mkt(
    dex: str,
    base: str,
    *,
    mark_px: float,
    funding_apr_pct: float,
    oracle_px: float | None = None,
) -> hip3_arb.Hip3BuilderMarket:
    ora = mark_px if oracle_px is None else oracle_px
    return hip3_arb.Hip3BuilderMarket(
        dex=dex,
        dex_full_name=f"{dex} Builder",
        full_symbol=f"{dex}:{base}",
        base_symbol=base,
        mark_px=mark_px,
        oracle_px=ora,
        basis_vs_oracle_bps=0.0,
        funding_rate_h=funding_apr_pct / 100.0 / h.HOURS_PER_YEAR,
        funding_apr_pct=funding_apr_pct,
        day_vol_usd=2_500_000.0,
        oi_usd=5_000_000.0,
        only_isolated=True,
        max_leverage=10,
        growth_mode=False,
        est_taker_fee_bps=4.5,
        est_maker_fee_bps=1.5,
    )


# --------------------------------------------------------------------------- Finding 1: F7 Monotonicity & Proxy Basis Break


@pytest.mark.parametrize("sleeve", ["hip3", "cross_dex", "cex_dex", "spot_perp_fwd", "spot_perp_rev"])
def test_tier5_f7_carry_exit_monotonicity_minus35_not_slower_than_minus19(tmp_path: Path, sleeve: str) -> None:
    t0 = 1_796_000_000_000

    def _run_seq(sub: Path, seq: list[float]) -> int | None:
        dt_h = 2
        for k, apr in enumerate(seq):
            ts = t0 + k * dt_h * 3_600_000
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
                    markets=[
                        _hip3_mkt("io", "NVDA", mark_px=150.0, funding_apr_pct=apr),
                        _hip3_mkt("xyz", "NVDA", mark_px=150.0, funding_apr_pct=0.0),
                    ],
                    book_fetcher=lambda _s: _l2(150.0),
                )
            elif sleeve == "cross_dex":
                r = xdx.run_cross_dex_paper_tick(
                    None,  # type: ignore[arg-type]
                    state_dir=sub,
                    cfg=xdx.CrossDexPaperConfig(
                        min_persistence_ticks=1,
                        min_hold_hours_before_soft_exit=12.0,
                        hard_flip_confirm_ticks=2,
                        ewma_exit_apr_pct=-18.0,
                    ),
                    now_ms=ts,
                    hl_quotes={"ETH": h.make_dex_quote("hyperliquid", "ETH", mark_px=2000.0, funding_apr_pct=apr)},
                    lighter_quotes={"ETH": h.make_dex_quote("lighter", "ETH", mark_px=2000.0, funding_apr_pct=0.0)},
                    extended_quotes={},
                    book_fetcher=lambda _d, _s: _l2(2000.0),
                )
            elif sleeve == "cex_dex":
                r = cdx.run_cex_dex_paper_tick(
                    state_dir=sub,
                    cfg=cdx.CexDexPaperConfig(
                        min_persistence_ticks=1,
                        min_hold_hours_before_soft_exit=8.0,
                        hard_flip_confirm_ticks=3,
                        ewma_exit_apr_pct=-18.0,
                        exit_cost_bleed_ratio=0.1,
                    ),
                    now_ms=ts,
                    hl_quotes={"ETH": h.make_dex_quote("hyperliquid", "ETH", mark_px=2000.0, funding_apr_pct=apr)},
                    cex_quotes_by_venue={
                        "okx": {"ETH": h.make_dex_quote("okx", "ETH", raw_symbol="ETH-USDT-SWAP", mark_px=2000.0, funding_apr_pct=0.0)},
                        "bybit": {},
                        "binance": {},
                    },
                    book_fetcher=lambda _v, _s, _c="": _l2(2000.0),
                )
            elif sleeve == "spot_perp_fwd":
                r = spa.run_spot_perp_paper_tick(
                    state_dir=sub,
                    cfg=spa.SpotPerpPaperConfig(
                        min_clean_streak=1,
                        require_hlp_hurdle=False,
                        require_capital_adjusted_hurdle=False,
                        enforce_half_life_gate=False,
                        enforce_settlement_window=False,
                        min_hold_hours_before_soft_exit=16.0,
                        hard_flip_confirm_ticks=2,
                        ewma_exit_apr_pct=-18.0,
                    ),
                    now_ms=ts,
                    markets=[h.make_spot_perp_market("ETH", spot_mid_px=2000.0, perp_mark_px=2000.0, funding_apr_pct=apr)],
                    book_fetcher=lambda _s: _l2(2000.0),
                    hlp_summary=(8.0, 1e8),
                )
            else:
                mkt_apr = (-apr - 5.0) if k > 0 else -60.0
                r = spa.run_spot_perp_paper_tick(
                    state_dir=sub,
                    cfg=spa.SpotPerpPaperConfig(
                        min_clean_streak=1,
                        require_hlp_hurdle=False,
                        require_capital_adjusted_hurdle=False,
                        enforce_half_life_gate=False,
                        enforce_settlement_window=False,
                        enable_reverse_carry=True,
                        default_spot_borrow_apr_pct=5.0,
                        min_hold_hours_before_soft_exit=16.0,
                        hard_flip_confirm_ticks=2,
                        ewma_exit_apr_pct=-18.0,
                    ),
                    now_ms=ts,
                    markets=[h.make_spot_perp_market("ETH", spot_mid_px=2000.0, perp_mark_px=2000.0, funding_apr_pct=mkt_apr)],
                    book_fetcher=lambda _s: _l2(2000.0),
                    hlp_summary=(8.0, 1e8),
                )
            if k == 0:
                assert len(r["state"]["positions"]) == 1
            elif len(r["state"]["positions"]) == 0:
                return k
        return None

    warmup = [120.0] * 9  # reach >= 16h held before testing flip
    exit_19 = _run_seq(tmp_path / "m19", warmup + [-18.0, -19.0, -19.0, -19.0])
    exit_35 = _run_seq(tmp_path / "m35", warmup + [-18.0, -35.0, -35.0, -35.0])
    assert exit_19 is not None and exit_35 is not None
    assert exit_35 <= exit_19


def test_tier5_spot_perp_proxy_basis_break_not_shadowed_by_hard_flip(tmp_path: Path) -> None:
    t0 = 1_796_000_000_000
    cfg = spa.SpotPerpPaperConfig(
        min_clean_streak=1,
        require_hlp_hurdle=False,
        require_capital_adjusted_hurdle=False,
        enforce_half_life_gate=False,
        enforce_settlement_window=False,
        allow_proxy_hedges=True,
        max_proxy_basis_bps=120.0,
        hard_flip_apr_pct=-20.0,
        hard_flip_confirm_ticks=3,
    )
    mkt_open = h.make_spot_perp_market(
        "PAXG",
        spot_token="XAUT0",
        spot_pair="@999",
        spot_mid_px=2600.0,
        perp_mark_px=2600.0,
        funding_apr_pct=45.0,
        is_proxy_hedge=True,
    )
    r0 = spa.run_spot_perp_paper_tick(
        state_dir=tmp_path,
        cfg=cfg,
        now_ms=t0,
        markets=[mkt_open],
        book_fetcher=lambda _s: _l2(2600.0),
        hlp_summary=(8.0, 1e8),
    )
    assert "PAXG" in r0["state"]["positions"]

    # Simultaneous hard_flip (-25% <= -20%, streak=1 < 3) AND proxy basis break (+190 bps > 1.5 * 120 = 180 bps)
    mkt_break = h.make_spot_perp_market(
        "PAXG",
        spot_token="XAUT0",
        spot_pair="@999",
        spot_mid_px=2600.0,
        perp_mark_px=2600.0 * 1.019,
        funding_apr_pct=-25.0,
        is_proxy_hedge=True,
    )
    r1 = spa.run_spot_perp_paper_tick(
        state_dir=tmp_path,
        cfg=cfg,
        now_ms=t0 + 2 * 3_600_000,
        markets=[mkt_break],
        book_fetcher=lambda _s: _l2(2600.0),
        hlp_summary=(8.0, 1e8),
    )
    assert "PAXG" not in r1["state"]["positions"]
    close_tr = [tr for tr in r1["trades_this_tick"] if tr["action"] == "CLOSE"]
    assert len(close_tr) == 1
    assert str(close_tr[0]["reason"]).startswith("proxy_basis_break(")


# --------------------------------------------------------------------------- Finding 2: Non-Finite Mark / Funding Conservation


@pytest.mark.parametrize("engine", ["hip3", "cross_dex", "cex_dex", "spot_perp", "stat_arb", "boros"])
def test_tier5_nonfinite_mark_and_funding_preserve_equity_and_margin(tmp_path: Path, engine: str) -> None:
    t0 = 1_796_000_000_000
    t1 = t0 + 4 * 3_600_000
    nan = float("nan")
    inf = float("inf")

    if engine == "hip3":
        cfg = hp.Hip3PaperConfig(min_clean_streak=1, block_off_hours_entries=False)
        r0 = hp.run_hip3_paper_tick(
            state_dir=tmp_path,
            cfg=cfg,
            now_ms=t0,
            markets=[
                _hip3_mkt("io", "NVDA", mark_px=150.0, funding_apr_pct=60.0),
                _hip3_mkt("xyz", "NVDA", mark_px=150.0, funding_apr_pct=0.0),
            ],
            book_fetcher=lambda _s: _l2(150.0),
        )
        assert len(r0["state"]["positions"]) == 1
        r1 = hp.run_hip3_paper_tick(
            state_dir=tmp_path,
            cfg=cfg,
            now_ms=t1,
            markets=[
                _hip3_mkt("io", "NVDA", mark_px=nan, funding_apr_pct=nan),
                _hip3_mkt("xyz", "NVDA", mark_px=inf, funding_apr_pct=nan),
            ],
            book_fetcher=lambda _s: _l2(150.0),
        )
        st = r1["state"]
    elif engine == "cross_dex":
        cfg_xd = xdx.CrossDexPaperConfig(min_persistence_ticks=1)
        r0 = xdx.run_cross_dex_paper_tick(
            None,  # type: ignore[arg-type]
            state_dir=tmp_path,
            cfg=cfg_xd,
            now_ms=t0,
            hl_quotes={"ETH": h.make_dex_quote("hyperliquid", "ETH", mark_px=2000.0, funding_apr_pct=60.0)},
            lighter_quotes={"ETH": h.make_dex_quote("lighter", "ETH", mark_px=2000.0, funding_apr_pct=0.0)},
            extended_quotes={},
            book_fetcher=lambda _d, _s: _l2(2000.0),
        )
        assert len(r0["state"]["positions"]) == 1
        r1 = xdx.run_cross_dex_paper_tick(
            None,  # type: ignore[arg-type]
            state_dir=tmp_path,
            cfg=cfg_xd,
            now_ms=t1,
            hl_quotes={"ETH": h.make_dex_quote("hyperliquid", "ETH", mark_px=nan, funding_apr_pct=nan)},
            lighter_quotes={"ETH": h.make_dex_quote("lighter", "ETH", mark_px=2000.0, funding_apr_pct=inf)},
            extended_quotes={},
            book_fetcher=lambda _d, _s: _l2(2000.0),
        )
        st = r1["state"]
    elif engine == "cex_dex":
        cfg_cx = cdx.CexDexPaperConfig(min_persistence_ticks=1)
        r0 = cdx.run_cex_dex_paper_tick(
            state_dir=tmp_path,
            cfg=cfg_cx,
            now_ms=t0,
            hl_quotes={"ETH": h.make_dex_quote("hyperliquid", "ETH", mark_px=2000.0, funding_apr_pct=120.0)},
            cex_quotes_by_venue={
                "okx": {"ETH": h.make_dex_quote("okx", "ETH", raw_symbol="ETH-USDT-SWAP", mark_px=2000.0, funding_apr_pct=0.0)},
                "bybit": {},
                "binance": {},
            },
            book_fetcher=lambda _v, _s, _c="": _l2(2000.0),
        )
        assert len(r0["state"]["positions"]) == 1
        r1 = cdx.run_cex_dex_paper_tick(
            state_dir=tmp_path,
            cfg=cfg_cx,
            now_ms=t1,
            hl_quotes={"ETH": h.make_dex_quote("hyperliquid", "ETH", mark_px=nan, funding_apr_pct=nan)},
            cex_quotes_by_venue={
                "okx": {"ETH": h.make_dex_quote("okx", "ETH", raw_symbol="ETH-USDT-SWAP", mark_px=2000.0, funding_apr_pct=0.0)},
                "bybit": {},
                "binance": {},
            },
            book_fetcher=lambda _v, _s, _c="": _l2(2000.0),
        )
        st = r1["state"]
    elif engine == "spot_perp":
        cfg_sp = spa.SpotPerpPaperConfig(
            min_clean_streak=1,
            require_hlp_hurdle=False,
            require_capital_adjusted_hurdle=False,
            enforce_half_life_gate=False,
            enforce_settlement_window=False,
        )
        r0 = spa.run_spot_perp_paper_tick(
            state_dir=tmp_path,
            cfg=cfg_sp,
            now_ms=t0,
            markets=[h.make_spot_perp_market("ETH", spot_mid_px=2000.0, perp_mark_px=2000.0, funding_apr_pct=45.0)],
            book_fetcher=lambda _s: _l2(2000.0),
            hlp_summary=(8.0, 1e8),
        )
        assert len(r0["state"]["positions"]) == 1
        r1 = spa.run_spot_perp_paper_tick(
            state_dir=tmp_path,
            cfg=cfg_sp,
            now_ms=t1,
            markets=[h.make_spot_perp_market("ETH", spot_mid_px=nan, perp_mark_px=inf, funding_apr_pct=nan)],
            book_fetcher=lambda _s: _l2(2000.0),
            hlp_summary=(8.0, 1e8),
        )
        st = r1["state"]
    elif engine == "stat_arb":
        ca, cb = h.make_cointegrated_candles(n_bars=90, shock_z=2.5, seed=7)
        cfg_sa = sa.StatArbPaperConfig(
            entry_z=2.0,
            min_half_life_hours=1.0,
            max_half_life_hours=200.0,
            enable_stationarity_filter=False,
            use_alo_maker=False,
        )
        r0 = sa.run_stat_arb_paper_tick(
            state_dir=tmp_path,
            cfg=cfg_sa,
            now_ms=t0,
            pairs=[("ETH", "BTC")],
            candle_closes={"ETH": ca, "BTC": cb},
            live_marks={"ETH": ca[-1], "BTC": cb[-1]},
            funding_rates_h={"ETH": 0.0001, "BTC": 0.0001},
            book_fetcher=lambda c: _l2(ca[-1] if c == "ETH" else cb[-1]),
        )
        assert len(r0["state"]["positions"]) == 1
        r1 = sa.run_stat_arb_paper_tick(
            state_dir=tmp_path,
            cfg=cfg_sa,
            now_ms=t1,
            pairs=[("ETH", "BTC")],
            candle_closes={"ETH": ca, "BTC": cb},
            live_marks={"ETH": nan, "BTC": inf},
            funding_rates_h={"ETH": nan, "BTC": inf},
            book_fetcher=lambda c: _l2(ca[-1] if c == "ETH" else cb[-1]),
        )
        st = r1["state"]
    else:
        cfg_b = bp.BorosPaperConfig()
        r0 = bp.run_boros_paper_tick(
            state_dir=tmp_path,
            cfg=cfg_b,
            now_ms=t0,
            snapshot=h.make_boros_snapshot(
                [
                    h.make_boros_market(
                        market_id="BTC-HL",
                        symbol="BTC",
                        mark_apr_pct=5.0,
                        best_bid_apr_pct=9.0,
                        best_ask_apr_pct=10.0,
                        floating_apr_pct=35.0,
                        days_to_maturity=40.0,
                    )
                ],
                observed_at_ms=t0,
            ),
        )
        assert len(r0["state"]["positions"]) == 1
        r1 = bp.run_boros_paper_tick(
            state_dir=tmp_path,
            cfg=cfg_b,
            now_ms=t1,
            snapshot=h.make_boros_snapshot(
                [
                    h.make_boros_market(
                        market_id="BTC-HL",
                        symbol="BTC",
                        mark_apr_pct=nan,
                        best_bid_apr_pct=nan,
                        best_ask_apr_pct=nan,
                        floating_apr_pct=nan,
                        days_to_maturity=39.8,
                    )
                ],
                observed_at_ms=t1,
            ),
        )
        st = r1["state"]

    cash_key = "free_collateral_usd" if engine == "boros" else "free_cash_usd"
    assert math.isfinite(float(st["equity_usd"]))
    assert math.isfinite(float(st[cash_key]))
    assert abs(float(st["equity_usd"]) - float(r0["state"]["equity_usd"])) < 500.0
    _assert_no_nonfinite_json(st)
    persisted = json.loads((tmp_path / "state.json").read_text(encoding="utf-8"))
    _assert_no_nonfinite_json(persisted)


# --------------------------------------------------------------------------- Finding 3: Malformed Persisted State Recovery


@pytest.mark.parametrize("engine", ["hip3", "cross_dex", "cex_dex", "spot_perp", "stat_arb", "autopilot", "boros"])
@pytest.mark.parametrize("bad_ts", [float("nan"), float("inf"), "bad"])
def test_tier5_corrupt_state_fields_recover_cleanly(tmp_path: Path, engine: str, bad_ts: Any) -> None:
    t0 = 1_796_000_000_000
    corrupt_state: dict[str, Any] = {
        "starting_capital_usd": 50_000.0,
        "equity_usd": "bad",
        "last_tick_ms": bad_ts,
        "last_clamped_ms": bad_ts,
        "nav_guard_pending_ms": bad_ts,
        "nav_guard_pending_ret_pct": float("nan"),
        "positions": {},
    }
    if engine in {"hip3", "cross_dex", "cex_dex", "spot_perp", "stat_arb"}:
        corrupt_state["free_cash_usd"] = float("nan")
        corrupt_state["cum_idle_yield_usd"] = "bad"
    if engine in {"hip3", "cross_dex", "cex_dex", "spot_perp"}:
        corrupt_state["last_risk_check_ms"] = "bad"
        corrupt_state["last_idle_accrual_ms"] = bad_ts
    if engine == "boros":
        corrupt_state["free_collateral_usd"] = float("nan")
        corrupt_state["cum_funding_usd"] = "bad"
        corrupt_state["cum_mtm_usd"] = bad_ts
        corrupt_state["cum_costs_usd"] = "bad"
        corrupt_state["hwm_equity_usd"] = bad_ts
        corrupt_state["max_dd_pct"] = bad_ts
        corrupt_state["current_dd_pct"] = "bad"
        corrupt_state["closed_trades_count"] = bad_ts
        corrupt_state["nav_guard_triggers"] = bad_ts
    if engine == "autopilot":
        corrupt_state.pop("positions", None)
        corrupt_state["gross_equity_usd"] = "bad"
        corrupt_state["net_equity_usd"] = float("nan")
        corrupt_state["hwm_net_share_price"] = bad_ts
        corrupt_state["cum_tier0_lending_yield_usd"] = "bad"
        corrupt_state["last_rebalance_ms"] = bad_ts
        corrupt_state["accrued_perf_fee_usd"] = bad_ts
        corrupt_state["pre_perf_net_equity_usd"] = bad_ts
        corrupt_state["cta_marks_ts_ms"] = bad_ts
    state_dir = tmp_path / engine
    state_dir.mkdir(parents=True, exist_ok=True)
    # Write raw JSON (including non-standard NaN/Infinity tokens to simulate Python-dumped JSON)
    (state_dir / "state.json").write_text(json.dumps(corrupt_state), encoding="utf-8")

    if engine == "hip3":
        res = hp.run_hip3_paper_tick(state_dir=state_dir, now_ms=t0, markets=[], book_fetcher=lambda _s: _l2(100.0))
        st = res["state"]
    elif engine == "cross_dex":
        res = xdx.run_cross_dex_paper_tick(
            None,  # type: ignore[arg-type]
            state_dir=state_dir,
            now_ms=t0,
            hl_quotes={},
            lighter_quotes={},
            extended_quotes={},
            book_fetcher=lambda _d, _s: _l2(100.0),
        )
        st = res["state"]
    elif engine == "cex_dex":
        res = cdx.run_cex_dex_paper_tick(
            state_dir=state_dir,
            now_ms=t0,
            hl_quotes={},
            cex_quotes_by_venue={"okx": {}, "bybit": {}, "binance": {}},
            book_fetcher=lambda _v, _s, _c="": _l2(100.0),
        )
        st = res["state"]
    elif engine == "spot_perp":
        res = spa.run_spot_perp_paper_tick(
            state_dir=state_dir,
            now_ms=t0,
            markets=[],
            book_fetcher=lambda _s: _l2(100.0),
            hlp_summary=(8.0, 1e8),
        )
        st = res["state"]
    elif engine == "stat_arb":
        ca, cb = h.make_cointegrated_candles(n_bars=40, shock_z=0.5, seed=3)
        res = sa.run_stat_arb_paper_tick(
            state_dir=state_dir,
            now_ms=t0,
            pairs=[("ETH", "BTC")],
            candle_closes={"ETH": ca, "BTC": cb},
            live_marks={"ETH": ca[-1], "BTC": cb[-1]},
            book_fetcher=lambda _c: _l2(2000.0),
        )
        st = res["state"]
    elif engine == "autopilot":
        ap_root = tmp_path / "ap_root"
        h.seed_sleeve_state(ap_root, "spot_perp_paper", equity_usd=50_000.0)
        ap_dir = ap_root / "hl_autopilot"
        ap_dir.mkdir(parents=True, exist_ok=True)
        (ap_dir / "state.json").write_text(json.dumps(corrupt_state), encoding="utf-8")
        res = ap.run_autopilot_tick(
            data_root=ap_root,
            state_dir=ap_dir,
            now_ms=t0,
            daily_closes=h.make_daily_closes(n_days=30),
        )
        st = res["state"]
    else:
        res = bp.run_boros_paper_tick(state_dir=state_dir, now_ms=t0, snapshot=h.make_boros_snapshot([], observed_at_ms=t0))
        st = res["state"]

    if engine != "autopilot":
        assert res["status"] == "ok"
    else:
        assert math.isfinite(float(st["net_equity_usd"]))
    assert math.isfinite(float(st["equity_usd"]))
    _assert_no_nonfinite_json(st)


# --------------------------------------------------------------------------- Finding 4: Non-Finite L2 Books (Taker & ALO)


@pytest.mark.parametrize("use_alo", [False, True])
@pytest.mark.parametrize("book_case", ["1lvl_nan", "2lvl_nan_at_0", "nan_sz"])
@pytest.mark.parametrize("engine", ["hip3", "cross_dex", "cex_dex", "spot_perp"])
def test_tier5_nonfinite_l2_blocks_both_taker_and_alo_and_logs_invalid_book(
    tmp_path: Path, engine: str, book_case: str, use_alo: bool
) -> None:
    t0 = 1_796_000_000_000
    nan = float("nan")
    good = ([(2000.0, 1000.0)], [(2000.4, 1000.0)])
    if book_case == "1lvl_nan":
        bad = ([(nan, 1000.0)], [(2000.4, 1000.0)])
    elif book_case == "2lvl_nan_at_0":
        bad = ([(nan, 1000.0), (1999.8, 1000.0)], [(2000.4, 1000.0), (2000.8, 1000.0)])
    else:
        bad = ([(2000.0, nan)], [(2000.4, 1000.0)])

    assert cds.compute_executable_cross_dex_entry_bps(bad[0], bad[1], good[0], good[1], short_hl=True, clip_usd=5000.0) == (
        None,
        None,
        False,
    )

    if engine == "hip3":
        good_mu = ([(100.0, 10_000.0)], [(100.02, 10_000.0)])
        bad_mu = ([(nan, 10_000.0)], [(100.02, 10_000.0)]) if book_case != "nan_sz" else ([(100.0, nan)], [(100.02, 10_000.0)])
        r = hp.run_hip3_paper_tick(
            state_dir=tmp_path,
            cfg=hp.Hip3PaperConfig(min_clean_streak=1, block_off_hours_entries=False, use_passive_alo=use_alo, use_taker_fees=not use_alo),
            now_ms=t0,
            markets=[
                _hip3_mkt("io", "MU", mark_px=100.01, funding_apr_pct=125.0),
                _hip3_mkt("xyz", "MU", mark_px=100.01, funding_apr_pct=0.0),
            ],
            book_fetcher=lambda sym: bad_mu if sym.startswith("io:") else good_mu,
        )
    elif engine == "cross_dex":
        r = xdx.run_cross_dex_paper_tick(
            None,  # type: ignore[arg-type]
            state_dir=tmp_path,
            cfg=xdx.CrossDexPaperConfig(min_persistence_ticks=1, use_passive_alo=use_alo, use_hl_maker_fee=use_alo),
            now_ms=t0,
            hl_quotes={"ETH": h.make_dex_quote("hyperliquid", "ETH", mark_px=2000.2, funding_apr_pct=125.0)},
            lighter_quotes={"ETH": h.make_dex_quote("lighter", "ETH", mark_px=2000.2, funding_apr_pct=0.0)},
            extended_quotes={},
            book_fetcher=lambda dex, _s: bad if dex == "hyperliquid" else good,
        )
    elif engine == "cex_dex":
        # Test corrupt CEX book too (default cex_alo_active=False -> tests L2 fallback defense!)
        r = cdx.run_cex_dex_paper_tick(
            state_dir=tmp_path,
            cfg=cdx.CexDexPaperConfig(min_persistence_ticks=1, use_passive_alo=use_alo, use_hl_maker_fee=use_alo),
            now_ms=t0,
            hl_quotes={"ETH": h.make_dex_quote("hyperliquid", "ETH", mark_px=2000.2, funding_apr_pct=125.0)},
            cex_quotes_by_venue={
                "okx": {"ETH": h.make_dex_quote("okx", "ETH", raw_symbol="ETH-USDT-SWAP", mark_px=2000.2, funding_apr_pct=0.0)},
                "bybit": {},
                "binance": {},
            },
            book_fetcher=lambda v, _s, _c="": good if v == "hyperliquid" else bad,
        )
    else:
        r = spa.run_spot_perp_paper_tick(
            state_dir=tmp_path,
            cfg=spa.SpotPerpPaperConfig(
                min_clean_streak=1,
                require_hlp_hurdle=False,
                require_capital_adjusted_hurdle=False,
                enforce_half_life_gate=False,
                enforce_settlement_window=False,
                use_alo_maker_execution=use_alo,
            ),
            now_ms=t0,
            markets=[h.make_spot_perp_market("ETH", spot_mid_px=2000.2, perp_mark_px=2000.2, funding_apr_pct=45.0)],
            book_fetcher=lambda sym: bad if sym == "ETH" else good,
            hlp_summary=(8.0, 1e8),
        )

    assert r["state"]["positions"] == {}
    if use_alo and book_case in {"1lvl_nan", "2lvl_nan_at_0"} and engine in {"hip3", "cross_dex", "spot_perp"}:
        assert r["state"]["recent_gate_rejections"]
        assert "invalid_book" in r["state"]["recent_gate_rejections"][-1]["detail"]


# --------------------------------------------------------------------------- Findings 5-8 & Spot+Perp Deleverage Conservation


def test_tier5_findings_5_to_8_adversarial_matrix(caplog: pytest.LogCaptureFixture) -> None:
    # Finding 5: HyperEVM RPC URL rejects userinfo credentials
    for bad_url in (
        "https://user:secret@rpc.hyperevm.example/v1",
        "http://token@127.0.0.1:8545",
        "https://apikey:@mainnet.hyperevm.invalid",
    ):
        with pytest.raises(ValueError, match="userinfo"):
            evm.rpc_call(None, "eth_blockNumber", [], rpc_url=bad_url)  # type: ignore[arg-type]

    # Finding 6: Passive execution quote side="sell" on sub-tick book halts safely without 1e10x tick jump
    bk_tiny = mm.L2BookSnapshot("TINY", 1_700_000_000_000, 1e-12, 1.0001e-12, 1e9, 1e9, 0.0, 1e-12, 1e-12, 1.0)
    q_sell = mm.compute_passive_execution_quote("TINY", "sell", book=bk_tiny, sz_decimals=4)
    assert q_sell.post_only_safe is False
    assert q_sell.halt_reason == "one_tick_floor_no_post_only_sell"
    assert q_sell.sz == 0.0
    assert math.isfinite(q_sell.limit_px)

    # Finding 7: np.bool_ / Python bool coercion, -inf sigma halt, zero Pandas4Warning
    for mod in (bp, sa, spa, ap, cdx, hip3_arb):
        assert mod._f(True) == 0.0
        assert mod._f(np.bool_(True)) == 0.0
    assert bp._opt_f(np.bool_(False)) is None

    spec = te.AssetSpec("ETH", sz_decimals=4, max_leverage=25)
    bk_mm = mm.L2BookSnapshot("ETH", 1_700_000_000_000, 1999.2, 2000.8, 10.0, 10.0, 0.0, 2000.0, 2000.0, 8.0)
    dec_ninf = mm.compute_as_quotes(bk_mm, spec, inventory_sz=0.0, sigma_tau_bps=float("-inf"))
    assert dec_ninf.halt_reason == "non_finite_sigma"
    assert dec_ninf.sigma_tau_bps >= 0.0 and math.isfinite(dec_ninf.sigma_tau_bps)
    dec_pinf = mm.compute_as_quotes(bk_mm, spec, inventory_sz=0.0, sigma_tau_bps=float("inf"))
    assert dec_pinf.halt_reason is not None and dec_pinf.halt_reason.startswith("high_volatility:")

    idx1 = pd.date_range("2026-01-01", periods=10, freq="D", tz="UTC")
    idx2 = pd.date_range("2026-01-03", periods=10, freq="D", tz="UTC")
    s1 = pd.Series([0.01 * (i % 3) for i in range(10)], index=idx1)
    s2 = pd.Series([0.01 * ((i + 1) % 3) for i in range(10)], index=idx2)
    with warnings.catch_warnings(record=True) as wrec:
        warnings.simplefilter("always")
        corr_res = har.compute_shrunk_correlation_matrix({"A": s1, "B": s2}, min_corr_days=5)
        assert corr_res["global_overlap_days"] == 8
        assert not [w for w in wrec if "Pandas4Warning" in w.category.__name__ or "Sorting by default" in str(w.message)]

    # Finding 8: NaN unrealizedPnl in detect_coin_stop_loss_and_cooldowns logs warning & fails closed
    acct_nan = te.AccountSnapshot(
        equity_usd=10_000.0,
        free_margin_usd=9_000.0,
        positions_sz={"ETH": 1.0},
        position_entry_px={"ETH": 2500.0},
        position_unrealized_pnl_usd={"ETH": float("nan")},
        open_orders=[],
        observed_at_ms=1_700_000_000_000,
    )
    caplog.clear()
    trig, _, sl_set = te.detect_coin_stop_loss_and_cooldowns(
        acct_nan,
        te.RiskLimits(max_coin_unrealized_loss_pct_equity=1.5),
    )
    assert trig == ["ETH"] and sl_set == {"ETH"}
    assert "non-finite unrealizedPnl" in caplog.text

    # When finite mark fallback exists and position is in profit, fallback mark governs cleanly
    trig_ok, _, sl_ok = te.detect_coin_stop_loss_and_cooldowns(
        acct_nan,
        te.RiskLimits(max_coin_unrealized_loss_pct_equity=1.5),
        reference_px={"ETH": 2550.0},
    )
    assert trig_ok == [] and sl_ok == set()


def test_tier5_spot_perp_non_pm_partial_deleverage_conserves_equity_when_raw_freed_negative(tmp_path: Path) -> None:
    """Exercise non-PM partial deleverage with spot_collateral_usd < perp_ntl * fee_rate (raw_freed < 0)."""
    t0 = 1_796_000_000_000
    t1 = t0 + 4 * 3_600_000
    cfg = spa.SpotPerpPaperConfig(
        starting_capital_usd=20_000.0,
        hlp_reserve_share=0.0,
        min_cash_buffer_share=0.05,
        slot_equity_usd=10_000.0,
        min_clean_streak=1,
        require_hlp_hurdle=False,
        require_capital_adjusted_hurdle=False,
        enforce_half_life_gate=False,
        enforce_settlement_window=False,
        enable_portfolio_margin=False,
        enable_reverse_carry=True,
        default_spot_borrow_apr_pct=0.0,
        enable_treasury_auto_sweep=False,
        use_maker_fees=False,
        spot_taker_fee_bps=25.0,
        perp_taker_fee_bps=25.0,  # 0.50% one-way fee
        max_payback_hours=400.0,
        max_tick_nav_jump_pct=0.0,
    )
    r0 = spa.run_spot_perp_paper_tick(
        state_dir=tmp_path,
        cfg=cfg,
        now_ms=t0,
        markets=[h.make_spot_perp_market("ETH", spot_mid_px=100.0, perp_mark_px=100.0, funding_apr_pct=-40.0, max_leverage=20)],
        book_fetcher=lambda _s: _l2(100.0),
        hlp_summary=(8.0, 1e8),
    )
    assert "ETH" in r0["state"]["positions"]

    # Seed low spot_collateral_usd so partial deleverage produces raw_freed < 0 while perp stays above mmr
    st_seed = json.loads((tmp_path / "state.json").read_text(encoding="utf-8"))
    pos = st_seed["positions"]["ETH"]
    pos["spot_collateral_usd"] = 10.0  # << perp_notional * 0.005 (~32)
    pos["perp_margin_usd"] = 1800.0
    pos["perp_liq_distance_pct"] = 20.0
    st_seed["free_cash_usd"] = 5000.0
    st_seed["equity_usd"] = round(10.0 + 1800.0 + 5000.0, 2)
    (tmp_path / "state.json").write_text(json.dumps(st_seed), encoding="utf-8")

    # Drop price slightly so perp (long in reverse carry) loses margin and triggers partial deleverage
    r1 = spa.run_spot_perp_paper_tick(
        state_dir=tmp_path,
        cfg=cfg,
        now_ms=t1,
        markets=[h.make_spot_perp_market("ETH", spot_mid_px=95.0, perp_mark_px=95.0, funding_apr_pct=-40.0, max_leverage=20)],
        book_fetcher=lambda _s: _l2(95.0),
        hlp_summary=(8.0, 1e8),
    )
    st1 = r1["state"]
    if "ETH" in st1["positions"]:
        p1 = st1["positions"]["ETH"]
        acct_eq = float(p1["spot_collateral_usd"]) + float(p1["perp_margin_usd"]) + float(st1["free_cash_usd"]) + float(st1["hlp_reserve_usd"])
    else:
        acct_eq = float(st1["free_cash_usd"]) + float(st1["hlp_reserve_usd"])
    assert abs(float(st1["equity_usd"]) - acct_eq) <= 0.05


# --------------------------------------------------------------------------- Round 2 Challenger Remediations (R2-1..R2-4)


def test_tier5_stat_arb_drops_partial_or_degenerate_pair_without_skewing_neutralization(tmp_path: Path) -> None:
    """R2-1: Drop any Stat-Arb pair with NaN/<=0/missing leg or coin_a == coin_b without skewing healthy pairs."""
    sa_path = tmp_path / "sa_partial_pair.json"
    sa_path.write_text(
        json.dumps(
            {
                "equity_usd": 10_000.0,
                "positions": {
                    "ETH/BTC": {
                        "coin_a": "ETH",
                        "coin_b": "BTC",
                        "sign_a": 1.0,
                        "notional_a_usd": float("nan"),
                        "notional_b_usd": 1_000.0,
                    },
                    "ARB/ZERO": {
                        "coin_a": "ARB",
                        "coin_b": "OP",
                        "sign_a": -1.0,
                        "notional_a_usd": 0.0,
                        "notional_b_usd": 1_000.0,
                    },
                    "SAME/COIN": {
                        "coin_a": "SUI",
                        "coin_b": "SUI",
                        "sign_a": 1.0,
                        "notional_a_usd": 1_000.0,
                        "notional_b_usd": 1_000.0,
                    },
                    "SOL/AVAX": {
                        "coin_a": "SOL",
                        "coin_b": "AVAX",
                        "sign_a": 1.0,
                        "notional_a_usd": 1_000.0,
                        "notional_b_usd": 1_000.0,
                    },
                },
            }
        ),
        encoding="utf-8",
    )
    pair_ws = te.stat_arb_state_to_pair_weights(sa_path)
    assert pair_ws == [{"SOL": pytest.approx(0.1), "AVAX": pytest.approx(-0.1)}]
    tw = te.stat_arb_state_to_target_weights(sa_path)
    assert tw == {"SOL": pytest.approx(0.1), "AVAX": pytest.approx(-0.1)}
    assert te.neutralize_target_weights(tw, max_gross=0.8) == {
        "SOL": pytest.approx(0.1),
        "AVAX": pytest.approx(-0.1),
    }


def test_tier5_autopilot_nav_guard_with_corrupt_persisted_fields(tmp_path: Path) -> None:
    """R2-2: Corrupt last_rebalance_ms/accrued_perf_fee_usd/pre_perf_net_equity_usd/cta_marks_ts_ms survive nav_guard_triggered=True."""
    t0 = 1_796_000_000_000
    t1 = t0 + 3_600_000
    ap_root = tmp_path / "ap_ng"
    h.seed_sleeve_state(ap_root, "spot_perp_paper", equity_usd=50_000.0)
    ap_dir = ap_root / "hl_autopilot"
    closes = h.make_daily_closes(n_days=30)

    r0 = ap.run_autopilot_tick(data_root=ap_root, state_dir=ap_dir, now_ms=t0, daily_closes=closes)
    assert math.isfinite(float(r0["state"]["net_equity_usd"]))

    # Corrupt persisted fields and spike spot_perp_paper equity (+500%) to trigger nav_guard_triggered=True
    st_corrupt = json.loads((ap_dir / "state.json").read_text(encoding="utf-8"))
    st_corrupt["last_rebalance_ms"] = "bad"
    st_corrupt["accrued_perf_fee_usd"] = float("nan")
    st_corrupt["pre_perf_net_equity_usd"] = "bad"
    st_corrupt["cta_marks_ts_ms"] = "bad"
    st_corrupt["hwm_net_share_price"] = float("nan")
    (ap_dir / "state.json").write_text(json.dumps(st_corrupt), encoding="utf-8")
    h.seed_sleeve_state(ap_root, "spot_perp_paper", equity_usd=300_000.0)

    r1 = ap.run_autopilot_tick(data_root=ap_root, state_dir=ap_dir, now_ms=t1, daily_closes=closes)
    st1 = r1["state"]
    assert st1["risk_telemetry"]["nav_guard_triggered"] is True
    assert math.isfinite(float(st1["equity_usd"]))
    assert math.isfinite(float(st1["net_equity_usd"]))
    assert isinstance(st1["cta_marks_ts_ms"], int) and st1["cta_marks_ts_ms"] > 0
    _assert_no_nonfinite_json(st1)


def test_tier5_boros_corrupt_counters_at_maturity_and_nav_guard(tmp_path: Path) -> None:
    """R2-3: Corrupt closed_trades_count, nav_guard_triggers, and missing_ticks recover cleanly at maturity and NAV guard."""
    t0 = 1_796_000_000_000
    t1 = t0 + 2 * 3_600_000
    cfg = bp.BorosPaperConfig(max_tick_nav_jump_pct=5.0)
    snap0 = h.make_boros_snapshot(
        [
            h.make_boros_market(
                market_id="BTC-HL",
                symbol="BTC",
                mark_apr_pct=10.0,
                best_bid_apr_pct=9.0,
                best_ask_apr_pct=10.0,
                floating_apr_pct=35.0,
                days_to_maturity=40.0,
            )
        ],
        observed_at_ms=t0,
    )

    # Case A: Maturity settlement with closed_trades_count="bad"
    dir_mat = tmp_path / "boros_mat"
    r0 = bp.run_boros_paper_tick(state_dir=dir_mat, cfg=cfg, now_ms=t0, snapshot=snap0)
    assert "BTC-HL" in r0["state"]["positions"]
    st_mat = json.loads((dir_mat / "state.json").read_text(encoding="utf-8"))
    st_mat["closed_trades_count"] = "bad"
    (dir_mat / "state.json").write_text(json.dumps(st_mat), encoding="utf-8")

    snap_mat = h.make_boros_snapshot(
        [
            h.make_boros_market(
                market_id="BTC-HL",
                symbol="BTC",
                mark_apr_pct=10.0,
                best_bid_apr_pct=9.0,
                best_ask_apr_pct=10.0,
                floating_apr_pct=35.0,
                days_to_maturity=0.0,
            )
        ],
        observed_at_ms=t1,
    )
    r_mat = bp.run_boros_paper_tick(state_dir=dir_mat, cfg=cfg, now_ms=t1, snapshot=snap_mat)
    assert r_mat["state"]["positions"] == {}
    assert r_mat["state"]["closed_trades_count"] == 1
    assert math.isfinite(float(r_mat["state"]["equity_usd"]))
    _assert_no_nonfinite_json(r_mat["state"])

    # Case B: NAV guard trigger with nav_guard_triggers="bad", missing_ticks="bad", and NaN inner position fields
    dir_ng = tmp_path / "boros_ng"
    bp.run_boros_paper_tick(state_dir=dir_ng, cfg=cfg, now_ms=t0, snapshot=snap0)
    st_ng = json.loads((dir_ng / "state.json").read_text(encoding="utf-8"))
    st_ng["nav_guard_triggers"] = "bad"
    st_ng["positions"]["BTC-HL"]["missing_ticks"] = "bad"
    st_ng["positions"]["BTC-HL"]["low_edge_streak"] = float("nan")
    st_ng["positions"]["BTC-HL"]["cum_funding_usd"] = float("nan")
    (dir_ng / "state.json").write_text(json.dumps(st_ng), encoding="utf-8")

    snap_jump = h.make_boros_snapshot(
        [
            h.make_boros_market(
                market_id="BTC-HL",
                symbol="BTC",
                mark_apr_pct=5000.0,
                best_bid_apr_pct=4999.0,
                best_ask_apr_pct=5000.0,
                floating_apr_pct=35.0,
                days_to_maturity=39.9,
            )
        ],
        observed_at_ms=t1,
    )
    r_ng = bp.run_boros_paper_tick(state_dir=dir_ng, cfg=cfg, now_ms=t1, snapshot=snap_jump)
    assert r_ng["state"]["nav_guard_triggered"] is True
    assert r_ng["state"]["nav_guard_triggers"] == 1
    assert r_ng["state"]["positions"]["BTC-HL"]["low_edge_streak"] == 0
    assert r_ng["state"]["positions"]["BTC-HL"]["cum_funding_usd"] == 0.0
    assert math.isfinite(float(r_ng["state"]["equity_usd"]))
    _assert_no_nonfinite_json(r_ng["state"])


# --------------------------------------------------------------------------- Round 3 Challenger Remediations (R3-1..R3-2)


def test_tier5_autopilot_corrupt_nested_cta_state_and_sleeve_positions(tmp_path: Path) -> None:
    """R3-1: Corrupted nested cta_state maps and sleeve positions='bad' recover without crash or NaN."""
    t0 = 1_796_000_000_000
    t1 = t0 + 3_600_000
    closes = h.make_daily_closes(n_days=30)

    # Case A: cta_state weights/last_closes non-dict ("bad")
    root_a = tmp_path / "ap_a"
    h.seed_sleeve_state(root_a, "spot_perp_paper", equity_usd=50_000.0)
    dir_a = root_a / "hl_autopilot"
    ap.run_autopilot_tick(data_root=root_a, state_dir=dir_a, now_ms=t0, daily_closes=closes)
    st_a = json.loads((dir_a / "state.json").read_text(encoding="utf-8"))
    st_a["cta_state"]["weights"] = "bad"
    st_a["cta_state"]["last_closes"] = "bad"
    (dir_a / "state.json").write_text(json.dumps(st_a), encoding="utf-8")
    r_a = ap.run_autopilot_tick(data_root=root_a, state_dir=dir_a, now_ms=t1, daily_closes=closes)
    assert math.isfinite(float(r_a["state"]["net_equity_usd"]))
    _assert_no_nonfinite_json(r_a["state"])

    # Case B: cta_state weights={"BTC": "bad"}
    root_b = tmp_path / "ap_b"
    h.seed_sleeve_state(root_b, "spot_perp_paper", equity_usd=50_000.0)
    dir_b = root_b / "hl_autopilot"
    ap.run_autopilot_tick(data_root=root_b, state_dir=dir_b, now_ms=t0, daily_closes=closes)
    st_b = json.loads((dir_b / "state.json").read_text(encoding="utf-8"))
    st_b["cta_state"]["weights"] = {"BTC": "bad"}
    (dir_b / "state.json").write_text(json.dumps(st_b), encoding="utf-8")
    r_b = ap.run_autopilot_tick(data_root=root_b, state_dir=dir_b, now_ms=t1, daily_closes=closes)
    assert math.isfinite(float(r_b["state"]["net_equity_usd"]))
    _assert_no_nonfinite_json(r_b["state"])

    # Case C: cta_state weights={"BTC": nan} with crisis_cta allocation = 0.0
    root_c = tmp_path / "ap_c"
    h.seed_sleeve_state(root_c, "spot_perp_paper", equity_usd=50_000.0)
    dir_c = root_c / "hl_autopilot"
    ap.run_autopilot_tick(data_root=root_c, state_dir=dir_c, now_ms=t0, daily_closes=closes)
    st_c = json.loads((dir_c / "state.json").read_text(encoding="utf-8"))
    st_c["sleeve_allocations_usd"]["crisis_cta"] = 0.0
    st_c["cta_state"]["weights"] = {"BTC": float("nan")}
    st_c["cta_state"]["last_closes"] = {"BTC": closes["BTC"][-1]}
    (dir_c / "state.json").write_text(json.dumps(st_c), encoding="utf-8")
    r_c = ap.run_autopilot_tick(data_root=root_c, state_dir=dir_c, now_ms=t1, daily_closes=closes)
    assert math.isfinite(float(r_c["state"]["net_equity_usd"]))
    _assert_no_nonfinite_json(r_c["state"])

    # Case D: hl_spot_perp_paper/state.json["positions"] = "bad" (collect_desk_sleeve_metrics + liquidity_ladder)
    root_d = tmp_path / "ap_d"
    h.seed_sleeve_state(root_d, "spot_perp_paper", equity_usd=50_000.0)
    sp_st = json.loads((root_d / "hl_spot_perp_paper" / "state.json").read_text(encoding="utf-8"))
    sp_st["positions"] = "bad"
    (root_d / "hl_spot_perp_paper" / "state.json").write_text(json.dumps(sp_st), encoding="utf-8")
    m_d = ap.collect_desk_sleeve_metrics(root_d)
    assert m_d["spot_perp_paper"]["positions_count"] == 0
    r_d = ap.run_autopilot_tick(data_root=root_d, state_dir=root_d / "hl_autopilot", now_ms=t0, daily_closes=closes)
    assert math.isfinite(float(r_d["state"]["net_equity_usd"]))
    _assert_no_nonfinite_json(r_d["state"])


def test_tier5_inner_positions_nan_recovery_normal_and_nav_guard(tmp_path: Path) -> None:
    """R3-2: NaN inside persisted positions survives normal ticks and nav_guard_triggered=True across stateful engines."""
    t0 = 1_796_000_000_000
    t1 = t0 + 4 * 3_600_000

    # 1a. Spot+Perp normal tick with NaN cum_funding_usd
    sp_dir = tmp_path / "sp_norm"
    sp_cfg = spa.SpotPerpPaperConfig(
        min_clean_streak=1,
        require_hlp_hurdle=False,
        require_capital_adjusted_hurdle=False,
        enforce_half_life_gate=False,
        enforce_settlement_window=False,
    )
    spa.run_spot_perp_paper_tick(
        state_dir=sp_dir,
        cfg=sp_cfg,
        now_ms=t0,
        markets=[h.make_spot_perp_market("ETH", spot_mid_px=2000.0, perp_mark_px=2000.0, funding_apr_pct=45.0)],
        book_fetcher=lambda _s: _l2(2000.0),
        hlp_summary=(8.0, 1e8),
    )
    sp_st = json.loads((sp_dir / "state.json").read_text(encoding="utf-8"))
    sp_st["positions"]["ETH"]["cum_funding_usd"] = float("nan")
    sp_st["positions"]["ETH"]["cum_basis_mtm_usd"] = float("nan")
    sp_st["positions"]["ETH"]["cum_cost_usd"] = "bad"
    (sp_dir / "state.json").write_text(json.dumps(sp_st), encoding="utf-8")
    r_sp_norm = spa.run_spot_perp_paper_tick(
        state_dir=sp_dir,
        cfg=sp_cfg,
        now_ms=t1,
        markets=[h.make_spot_perp_market("ETH", spot_mid_px=2000.0, perp_mark_px=2000.0, funding_apr_pct=45.0)],
        book_fetcher=lambda _s: _l2(2000.0),
        hlp_summary=(8.0, 1e8),
    )
    assert math.isfinite(float(r_sp_norm["state"]["positions"]["ETH"]["net_pnl_usd"]))
    _assert_no_nonfinite_json(r_sp_norm["state"])

    # 1b. Spot+Perp NAV guard trigger with NaN inside positions
    sp_ng_dir = tmp_path / "sp_ng"
    spa.run_spot_perp_paper_tick(
        state_dir=sp_ng_dir,
        cfg=sp_cfg,
        now_ms=t0,
        markets=[h.make_spot_perp_market("ETH", spot_mid_px=2000.0, perp_mark_px=2000.0, funding_apr_pct=45.0)],
        book_fetcher=lambda _s: _l2(2000.0),
        hlp_summary=(8.0, 1e8),
    )
    sp_ng_st = json.loads((sp_ng_dir / "state.json").read_text(encoding="utf-8"))
    sp_ng_st["positions"]["ETH"]["cum_funding_usd"] = float("nan")
    sp_ng_st["positions"]["ETH"]["cum_basis_mtm_usd"] = float("nan")
    sp_ng_st["positions"]["ETH"]["cum_cost_usd"] = "bad"
    (sp_ng_dir / "state.json").write_text(json.dumps(sp_ng_st), encoding="utf-8")
    r_sp_ng = spa.run_spot_perp_paper_tick(
        state_dir=sp_ng_dir,
        cfg=sp_cfg,
        now_ms=t1,
        markets=[h.make_spot_perp_market("ETH", spot_mid_px=2000.0, perp_mark_px=2000.0, funding_apr_pct=500_000.0)],
        book_fetcher=lambda _s: _l2(2000.0),
        hlp_summary=(8.0, 1e8),
    )
    assert r_sp_ng["state"]["risk_telemetry"]["nav_guard_triggered"] is True
    _assert_no_nonfinite_json(r_sp_ng["state"])

    # 2. HIP-3 NAV guard trigger with NaN inside positions
    hp_dir = tmp_path / "hp_ng"
    hp_cfg = hp.Hip3PaperConfig(min_clean_streak=1, block_off_hours_entries=False, max_tick_nav_jump_pct=5.0)
    hp.run_hip3_paper_tick(
        state_dir=hp_dir,
        cfg=hp_cfg,
        now_ms=t0,
        markets=[
            _hip3_mkt("io", "NVDA", mark_px=150.0, funding_apr_pct=60.0),
            _hip3_mkt("xyz", "NVDA", mark_px=150.0, funding_apr_pct=0.0),
        ],
        book_fetcher=lambda _s: _l2(150.0),
    )
    hp_st = json.loads((hp_dir / "state.json").read_text(encoding="utf-8"))
    hp_st["positions"]["NVDA"]["cum_funding_usd"] = float("nan")
    (hp_dir / "state.json").write_text(json.dumps(hp_st), encoding="utf-8")
    r_hp_ng = hp.run_hip3_paper_tick(
        state_dir=hp_dir,
        cfg=hp_cfg,
        now_ms=t1,
        markets=[
            _hip3_mkt("io", "NVDA", mark_px=150.0, funding_apr_pct=500_000.0),
            _hip3_mkt("xyz", "NVDA", mark_px=150.0, funding_apr_pct=0.0),
        ],
        book_fetcher=lambda _s: _l2(150.0),
    )
    assert r_hp_ng["state"]["nav_guard_triggered"] is True
    _assert_no_nonfinite_json(r_hp_ng["state"])

    # 3. Cross-DEX NAV guard trigger with NaN inside positions
    xd_dir = tmp_path / "xd_ng"
    xd_cfg = xdx.CrossDexPaperConfig(min_persistence_ticks=1, max_tick_nav_jump_pct=5.0)
    xdx.run_cross_dex_paper_tick(
        None,  # type: ignore[arg-type]
        state_dir=xd_dir,
        cfg=xd_cfg,
        now_ms=t0,
        hl_quotes={"ETH": h.make_dex_quote("hyperliquid", "ETH", mark_px=2000.0, funding_apr_pct=60.0)},
        lighter_quotes={"ETH": h.make_dex_quote("lighter", "ETH", mark_px=2000.0, funding_apr_pct=0.0)},
        extended_quotes={},
        book_fetcher=lambda _d, _s: _l2(2000.0),
    )
    xd_st = json.loads((xd_dir / "state.json").read_text(encoding="utf-8"))
    xd_st["positions"]["ETH"]["cum_funding_usd"] = float("nan")
    (xd_dir / "state.json").write_text(json.dumps(xd_st), encoding="utf-8")
    r_xd_ng = xdx.run_cross_dex_paper_tick(
        None,  # type: ignore[arg-type]
        state_dir=xd_dir,
        cfg=xd_cfg,
        now_ms=t1,
        hl_quotes={"ETH": h.make_dex_quote("hyperliquid", "ETH", mark_px=2000.0, funding_apr_pct=500_000.0)},
        lighter_quotes={"ETH": h.make_dex_quote("lighter", "ETH", mark_px=2000.0, funding_apr_pct=0.0)},
        extended_quotes={},
        book_fetcher=lambda _d, _s: _l2(2000.0),
    )
    assert r_xd_ng["state"]["nav_guard_triggered"] is True
    _assert_no_nonfinite_json(r_xd_ng["state"])

    # 4. CEX-DEX NAV guard trigger with NaN inside positions
    cx_dir = tmp_path / "cx_ng"
    cx_cfg = cdx.CexDexPaperConfig(min_persistence_ticks=1, max_tick_nav_jump_pct=5.0)
    cdx.run_cex_dex_paper_tick(
        state_dir=cx_dir,
        cfg=cx_cfg,
        now_ms=t0,
        hl_quotes={"ETH": h.make_dex_quote("hyperliquid", "ETH", mark_px=2000.0, funding_apr_pct=120.0)},
        cex_quotes_by_venue={
            "okx": {"ETH": h.make_dex_quote("okx", "ETH", raw_symbol="ETH-USDT-SWAP", mark_px=2000.0, funding_apr_pct=0.0)},
            "bybit": {},
            "binance": {},
        },
        book_fetcher=lambda _v, _s, _c="": _l2(2000.0),
    )
    cx_st = json.loads((cx_dir / "state.json").read_text(encoding="utf-8"))
    cx_st["positions"]["ETH"]["cum_funding_usd"] = float("nan")
    (cx_dir / "state.json").write_text(json.dumps(cx_st), encoding="utf-8")
    r_cx_ng = cdx.run_cex_dex_paper_tick(
        state_dir=cx_dir,
        cfg=cx_cfg,
        now_ms=t1,
        hl_quotes={"ETH": h.make_dex_quote("hyperliquid", "ETH", mark_px=2000.0, funding_apr_pct=500_000.0)},
        cex_quotes_by_venue={
            "okx": {"ETH": h.make_dex_quote("okx", "ETH", raw_symbol="ETH-USDT-SWAP", mark_px=2000.0, funding_apr_pct=0.0)},
            "bybit": {},
            "binance": {},
        },
        book_fetcher=lambda _v, _s, _c="": _l2(2000.0),
    )
    assert r_cx_ng["state"]["nav_guard_triggered"] is True
    _assert_no_nonfinite_json(r_cx_ng["state"])

    # 5. Stat-Arb NAV guard trigger with NaN inside positions
    sa_dir = tmp_path / "sa_ng"
    ca, cb = h.make_cointegrated_candles(n_bars=90, shock_z=2.5, seed=7)
    sa_cfg = sa.StatArbPaperConfig(
        entry_z=2.0,
        min_half_life_hours=1.0,
        max_half_life_hours=200.0,
        enable_stationarity_filter=False,
        use_alo_maker=False,
        max_tick_nav_jump_pct=5.0,
    )
    sa.run_stat_arb_paper_tick(
        state_dir=sa_dir,
        cfg=sa_cfg,
        now_ms=t0,
        pairs=[("ETH", "BTC")],
        candle_closes={"ETH": ca, "BTC": cb},
        live_marks={"ETH": ca[-1], "BTC": cb[-1]},
        funding_rates_h={"ETH": 0.0001, "BTC": 0.0001},
        book_fetcher=lambda c: _l2(ca[-1] if c == "ETH" else cb[-1]),
    )
    sa_st = json.loads((sa_dir / "state.json").read_text(encoding="utf-8"))
    sa_st["positions"]["ETH/BTC"]["cum_pair_pnl_usd"] = float("nan")
    (sa_dir / "state.json").write_text(json.dumps(sa_st), encoding="utf-8")
    r_sa_ng = sa.run_stat_arb_paper_tick(
        state_dir=sa_dir,
        cfg=sa_cfg,
        now_ms=t1,
        pairs=[("ETH", "BTC")],
        candle_closes={"ETH": ca, "BTC": cb},
        live_marks={"ETH": ca[-1] * 5.0, "BTC": cb[-1]},
        funding_rates_h={"ETH": 0.0001, "BTC": 0.0001},
        book_fetcher=lambda c: _l2(ca[-1] if c == "ETH" else cb[-1]),
    )
    assert r_sa_ng["state"]["risk_telemetry"]["nav_guard_triggered"] is True
    _assert_no_nonfinite_json(r_sa_ng["state"])


# --------------------------------------------------------------------------- Round 4 Challenger Remediations (R4-1..R4-2)


def test_tier5_r4_1_micro_alpha_corrupt_state_and_inner_positions(tmp_path: Path) -> None:
    """R4-1: hl_micro_alpha_paper recovers cleanly from corrupt persisted fields and inner NaN positions."""
    t0 = 1_796_000_000_000
    t1 = t0 + 2 * 3_600_000
    t2 = t1 + 2 * 3_600_000
    cfg = ma.MicroAlphaPaperConfig(max_tick_nav_jump_pct=5.0)

    def _snap(obs_ms: int, mark_px: float) -> dict[str, Any]:
        return {
            "observed_at_ms": obs_ms,
            "clusters": [
                {
                    "coin": "ETH",
                    "mark_px": mark_px,
                    "long_liq_0_2_usd": 35_000_000.0,
                    "long_liq_2_5_usd": 5_000_000.0,
                    "short_liq_0_2_usd": 0.0,
                    "short_liq_2_5_usd": 0.0,
                    "nearest_long_dist_pct": -1.5,
                    "nearest_short_dist_pct": 1.5,
                }
            ],
            "funding_micro": [
                {
                    "coin": "ETH",
                    "mark_px": mark_px,
                    "open_interest_usd": 50_000_000.0,
                    "funding_hourly_bps": 4.0,
                    "net_capture_1m_bps": 3.0,
                    "net_capture_5m_bps": 8.0,
                    "receiver_side": "short",
                }
            ],
        }

    # Case A: Corrupt top-level counters, timestamps, and non-dict positions/settlement_positions
    dir_a = tmp_path / "ma_corrupt"
    dir_a.mkdir(parents=True, exist_ok=True)
    (dir_a / "state.json").write_text(
        json.dumps(
            {
                "starting_capital_usd": 25_000.0,
                "equity_usd": float("nan"),
                "last_tick_ms": "bad",
                "last_clamped_ms": "bad",
                "snapshot_observed_at_ms": "bad",
                "nav_guard_triggers": "bad",
                "nav_guard_pending_ms": "bad",
                "nav_guard_pending_ret_pct": "bad",
                "settlement_trades_count": "bad",
                "bounce_trades_count": "bad",
                "positions": "bad",
                "settlement_positions": "bad",
                "seen_settlement_keys": "bad",
            }
        ),
        encoding="utf-8",
    )
    r_a = ma.run_micro_alpha_paper_tick(state_dir=dir_a, cfg=cfg, now_ms=t0, snapshot=_snap(t0, 2000.0))
    assert r_a["status"] == "ok"
    assert math.isfinite(float(r_a["state"]["equity_usd"]))
    _assert_no_nonfinite_json(r_a["state"])

    # Case B: Open filled H2 position + settlement position with NaN/bad fields across normal tick
    dir_b = tmp_path / "ma_norm"
    r_b0 = ma.run_micro_alpha_paper_tick(state_dir=dir_b, cfg=cfg, now_ms=t0, snapshot=_snap(t0, 2000.0))
    assert "ETH" in r_b0["state"]["positions"]
    assert "ETH" in r_b0["state"]["settlement_positions"]
    limit_px = float(r_b0["state"]["positions"]["ETH"]["limit_px"])
    # Fill resting ALO at limit_px
    r_b1 = ma.run_micro_alpha_paper_tick(state_dir=dir_b, cfg=cfg, now_ms=t1, snapshot=_snap(t1, limit_px))
    assert r_b1["state"]["positions"]["ETH"]["status"] == "open"
    st_b = json.loads((dir_b / "state.json").read_text(encoding="utf-8"))
    st_b["positions"]["ETH"]["cum_pnl_usd"] = float("nan")
    st_b["nav_guard_pending_ret_pct"] = "bad"
    st_b["nav_guard_triggers"] = "bad"
    if "ETH" in st_b.get("settlement_positions", {}):
        st_b["settlement_positions"]["ETH"]["opened_ms"] = "bad"
        st_b["settlement_positions"]["ETH"]["opened_snap_ms"] = "bad"
        st_b["settlement_positions"]["ETH"]["funding_hourly_bps"] = float("nan")
    (dir_b / "state.json").write_text(json.dumps(st_b), encoding="utf-8")
    r_b2 = ma.run_micro_alpha_paper_tick(state_dir=dir_b, cfg=cfg, now_ms=t2, snapshot=_snap(t2, limit_px * 1.001))
    assert r_b2["status"] == "ok"
    assert math.isfinite(float(r_b2["state"]["equity_usd"]))
    _assert_no_nonfinite_json(r_b2["state"])

    # Verify bool/np.bool_ rejection on _int_safe/_f/_opt_f
    for mod in (ma, pt):
        assert mod._int_safe(True, -1) == -1
        assert mod._int_safe(np.bool_(True), -1) == -1
        assert mod._f(True, -1.0) == -1.0
        assert mod._f(np.bool_(True), -1.0) == -1.0
        assert mod._opt_f(np.bool_(False)) is None

    # Case C: Open filled H2 position + NaN cum_pnl_usd + corrupt nav_guard_triggers hitting nav_guard_triggered=True
    dir_c = tmp_path / "ma_ng"
    r_c0 = ma.run_micro_alpha_paper_tick(state_dir=dir_c, cfg=cfg, now_ms=t0, snapshot=_snap(t0, 2000.0))
    limit_px_c = float(r_c0["state"]["positions"]["ETH"]["limit_px"])
    ma.run_micro_alpha_paper_tick(state_dir=dir_c, cfg=cfg, now_ms=t1, snapshot=_snap(t1, limit_px_c))
    st_c = json.loads((dir_c / "state.json").read_text(encoding="utf-8"))
    st_c["positions"]["ETH"]["cum_pnl_usd"] = float("nan")
    st_c["nav_guard_triggers"] = "bad"
    st_c["nav_guard_pending_ret_pct"] = "bad"
    (dir_c / "state.json").write_text(json.dumps(st_c), encoding="utf-8")
    r_c2 = ma.run_micro_alpha_paper_tick(state_dir=dir_c, cfg=cfg, now_ms=t2, snapshot=_snap(t2, limit_px_c * 20.0))
    assert r_c2["state"]["nav_guard_triggered"] is True
    assert r_c2["state"]["nav_guard_triggers"] == 1
    assert math.isfinite(float(r_c2["state"]["equity_usd"]))
    assert math.isfinite(float(r_c2["state"]["positions"]["ETH"]["cum_pnl_usd"]))
    _assert_no_nonfinite_json(r_c2["state"])


def test_tier5_r4_2_paper_tracker_corrupt_state_and_inner_positions(tmp_path: Path) -> None:
    """R4-2: paper_tracker.run_paper_tick recovers from corrupt persisted state and inner NaN positions."""
    from hl_quant import alpha_families as af
    from hl_quant import funding_arb as fa

    hour_ms = fa.HOUR_MS
    t0 = 1_796_000_000_000 - (1_796_000_000_000 % hour_ms)

    def _mkt(n_hours: int = 400, *, spike_last_px: float = 1.0) -> tuple[af.WideMarket, dict[str, pt.L2Quote]]:
        rng = np.random.default_rng(17)
        hours = t0 + np.arange(n_hours, dtype="int64") * hour_ms
        rows = []
        last_hl: dict[str, float] = {}
        for i in range(6):
            coin = f"C{i}"
            hl_px = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.003, n_hours)))
            if spike_last_px != 1.0 and i == 0:
                hl_px[-1] *= spike_last_px
            by_px = hl_px * (1.0 + rng.normal(0.0, 0.0005, n_hours))
            hl_rate = (2e-4 if i == 0 else -1e-4 if i == 1 else 0.0) + rng.normal(0.0, 1e-5, n_hours)
            last_hl[coin] = float(hl_px[-1])
            rows.append(
                pd.DataFrame(
                    {
                        "hour_ms": hours,
                        "coin": coin,
                        "hl_close": hl_px,
                        "hl_ret": pd.Series(hl_px).pct_change().to_numpy(),
                        "hl_notional_usd": np.full(n_hours, 500_000.0),
                        "hl_fund_next": hl_rate,
                        "hl_rate_h": hl_rate,
                        "bybit_close": by_px,
                        "bybit_ret": pd.Series(by_px).pct_change().to_numpy(),
                        "bybit_notional_usd": np.full(n_hours, 500_000.0),
                        "bybit_fund_next": np.zeros(n_hours),
                        "bybit_rate_h": np.zeros(n_hours),
                        "binance_close": by_px,
                        "binance_ret": pd.Series(by_px).pct_change().to_numpy(),
                        "binance_notional_usd": np.full(n_hours, 500_000.0),
                        "binance_fund_next": np.zeros(n_hours),
                        "binance_rate_h": np.zeros(n_hours),
                        "okx_close": by_px,
                        "okx_ret": pd.Series(by_px).pct_change().to_numpy(),
                        "okx_notional_usd": np.full(n_hours, 500_000.0),
                        "okx_fund_next": np.full(n_hours, -2e-4 if i == 0 else 0.0),
                        "okx_rate_h": np.full(n_hours, -2e-4 if i == 0 else 0.0),
                    }
                )
            )
        mkt = af.build_wide_market(pd.concat(rows, ignore_index=True))
        quotes = {
            c: pt.L2Quote(
                coin=c,
                best_bid=last_hl[c] * 0.9995,
                best_ask=last_hl[c] * 1.0005,
                mid_px=last_hl[c],
                spread_bps=10.0,
                top5_bid_usd=500_000.0,
                top5_ask_usd=500_000.0,
            )
            for c in mkt.coins
        }
        return mkt, quotes

    # Case A: Corrupt top-level state.json fields before first tick
    dir_a = tmp_path / "pt_corrupt"
    dir_a.mkdir(parents=True, exist_ok=True)
    (dir_a / "state.json").write_text(
        json.dumps(
            {
                "starting_capital_usd": 100_000.0,
                "equity_usd": float("nan"),
                "last_tick_hour_ms": "bad",
                "last_clamped_tick_hour_ms": "bad",
                "tick_count": "bad",
                "nav_guard_triggers": "bad",
                "nav_guard_pending_tick_hour_ms": "bad",
                "nav_guard_pending_ret_pct": "bad",
                "cum_funding_usd": "bad",
                "cum_price_pnl_usd": float("nan"),
                "cum_costs_usd": "bad",
                "positions": "bad",
            }
        ),
        encoding="utf-8",
    )
    m0, q0 = _mkt(400)
    r_a = pt.run_paper_tick(m0, q0, state_dir=dir_a, starting_capital_usd=100_000.0)
    assert r_a["status"] == "ok"
    assert math.isfinite(float(r_a["equity_usd"]))
    st_a = json.loads((dir_a / "state.json").read_text(encoding="utf-8"))
    _assert_no_nonfinite_json(st_a)

    # Case B: Open positions + inner NaN + corrupt nav_guard fields across normal & nav_guard_triggered=True ticks
    dir_b = tmp_path / "pt_open"
    r_b0 = pt.run_paper_tick(m0, q0, state_dir=dir_b, starting_capital_usd=100_000.0)
    assert r_b0["active_coins"] > 0
    st_b = json.loads((dir_b / "state.json").read_text(encoding="utf-8"))
    first_coin = "C0" if "C0" in st_b["positions"] else next(iter(st_b["positions"]))
    st_b["nav_guard_triggers"] = "bad"
    st_b["nav_guard_pending_ret_pct"] = "bad"
    st_b["positions"][first_coin]["cum_pnl_usd"] = float("nan")
    st_b["positions"][first_coin]["hl_qty"] = float("nan")
    (dir_b / "state.json").write_text(json.dumps(st_b), encoding="utf-8")

    m1, q1 = _mkt(401)
    r_b1 = pt.run_paper_tick(m1, q1, state_dir=dir_b, max_tick_nav_jump_pct=5.0)
    assert r_b1["status"] == "ok"
    assert math.isfinite(float(r_b1["equity_usd"]))
    st_b1 = json.loads((dir_b / "state.json").read_text(encoding="utf-8"))
    _assert_no_nonfinite_json(st_b1)

    # Re-corrupt and force nav_guard_triggered=True with 10x price jump
    st_b1["nav_guard_triggers"] = "bad"
    st_b1["nav_guard_pending_ret_pct"] = "bad"
    if first_coin in st_b1["positions"]:
        st_b1["positions"][first_coin]["cum_pnl_usd"] = float("nan")
    (dir_b / "state.json").write_text(json.dumps(st_b1), encoding="utf-8")
    m2, q2 = _mkt(402, spike_last_px=10.0)
    r_b2 = pt.run_paper_tick(m2, q2, state_dir=dir_b, max_tick_nav_jump_pct=5.0)
    assert r_b2["nav_guard_triggered"] is True
    assert math.isfinite(float(r_b2["equity_usd"]))
    st_b2 = json.loads((dir_b / "state.json").read_text(encoding="utf-8"))
    assert st_b2["nav_guard_triggers"] == 1
    _assert_no_nonfinite_json(st_b2)
