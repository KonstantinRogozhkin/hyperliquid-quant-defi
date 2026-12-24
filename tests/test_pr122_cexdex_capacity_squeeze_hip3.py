"""Regression tests for PR #122: CEXxDEX 4x capacity unlock, Lever 5 clock decoupling, discrete settlement, counterfactual rates & HIP-3 EWMA symmetry."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from hl_quant import cross_dex_scanner as cds
from hl_quant import hl_cex_dex_paper as cdp
from hl_quant import hl_counterfactual as cf
from hl_quant import hl_hip3_builder_arb as hip3
from hl_quant import hl_hip3_paper as h3p
from hl_quant.scheduler import build_job_specs
from scripts.analytics import run_hl_carry_risk_monitor as crm
from scripts.analytics import run_hl_cex_dex_paper_tick as cx_cli


def _ts_utc(y: int, m: int, d: int, h: int, minute: int = 0) -> int:
    return int(datetime(y, m, d, h, minute, tzinfo=timezone.utc).timestamp() * 1000)


def _q(
    dex: str,
    coin: str,
    px: float,
    apr_pct: float,
    *,
    raw_sym: str | None = None,
    interval_h: float = 8.0,
    next_ms: int = 0,
    vol_usd: float = 30_000_000.0,
    oi_usd: float = 15_000_000.0,
) -> cds.DexMarketQuote:
    return cds.DexMarketQuote(
        dex=dex,
        coin=coin,
        raw_symbol=raw_sym or (coin if dex == "hyperliquid" else f"{coin}-USDT-SWAP"),
        mark_px=px,
        oracle_px=px,
        funding_rate_h=apr_pct / (cds.HOURS_PER_YEAR * 100.0),
        funding_apr_pct=apr_pct,
        day_vol_usd=vol_usd,
        oi_usd=oi_usd,
        spread_bps=1.0,
        funding_interval_h=1.0 if dex == "hyperliquid" else interval_h,
        next_funding_ms=next_ms,
    )


def _deep_book(px: float = 100.0, qty_per_lvl: float = 500.0) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
    return (
        [(px * 0.9999, qty_per_lvl), (px * 0.9998, qty_per_lvl)],
        [(px * 1.0001, qty_per_lvl), (px * 1.0002, qty_per_lvl)],
    )


def _medium_book(px: float = 100.0) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
    # $3,000 tight at 1 bps, then $30,000 at 15 bps:
    # - Single $8k clip incurs ~10 bps slippage (> 4 bps cap -> fails single-clip!)
    # - Concave 4 x $2k slices fit cleanly inside $3k top-of-book (1 bps <= 4 bps cap) with $33k top-5 depth!
    return (
        [(px * 0.9999, 30.0), (px * 0.9985, 300.0)],
        [(px * 1.0001, 30.0), (px * 1.0015, 300.0)],
    )


def _thin_book(px: float = 100.0) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
    # Only $2,200 total top-5 depth -> $8k concave schedule infeasible in 180s -> adaptive steps down to $2k!
    return (
        [(px * 0.9999, 22.0)],
        [(px * 1.0001, 22.0)],
    )


# --------------------------------------------------------------------------- 1. CEXxDEX 4x capacity unlock


def test_cexdex_concave_slicing_unlocks_full_slot_instead_of_child_clip_truncation(tmp_path: Path) -> None:
    t0 = _ts_utc(2026, 12, 4, 6, 0)
    hl_q = {
        "DEEP": _q("hyperliquid", "DEEP", 100.0, 55.0),
        "MED": _q("hyperliquid", "MED", 100.0, 52.0),
        "THIN": _q("hyperliquid", "THIN", 100.0, 50.0),
    }
    okx_q = {
        "DEEP": _q("okx", "DEEP", 100.0, 0.0),
        "MED": _q("okx", "MED", 100.0, 0.0),
        "THIN": _q("okx", "THIN", 100.0, 0.0),
    }

    def _books(_v: str, raw_s: str, coin: str = "") -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
        key = coin or raw_s
        if key.startswith("DEEP"):
            return _deep_book(100.0)
        if key.startswith("MED"):
            return _medium_book(100.0)
        return _thin_book(100.0)

    cfg = cdp.CexDexPaperConfig(
        slot_notional_usd=8_000.0,
        child_clip_usd=2_000.0,
        min_adaptive_clip_usd=1_500.0,
        enable_concave_child_slicing=True,
        enable_adaptive_clip_sizing=True,
        enable_maker_first_legging=False,
        use_passive_alo=True,
        use_hl_maker_fee=True,
        use_maker_fees=True,
        max_l2_slip_bps=4.0,
        min_persistence_ticks=1,
        use_ewma_entry_gate=False,
        enforce_cex_settlement_clock=False,
        max_payback_hours=60.0,
        min_half_life_to_breakeven_ratio=0.0,
    )
    res = cdp.run_cex_dex_paper_tick(
        None,
        state_dir=tmp_path / "cx_cap",
        cfg=cfg,
        now_ms=t0,
        hl_quotes=hl_q,
        cex_quotes_by_venue={"okx": okx_q},
        book_fetcher=_books,
    )
    pos = res["state"]["positions"]
    # DEEP deploys full $8,000 (not truncated to $2,000!)
    assert pos["DEEP"]["leg_notional_usd"] == pytest.approx(8_000.0)
    assert pos["DEEP"]["concave_child_clip_usd"] == pytest.approx(2_000.0)
    assert pos["DEEP"]["concave_slice_count"] == 4

    # MED deploys full $8,000 via concave slicing BEFORE adaptive downsizing shrinks it!
    assert pos["MED"]["leg_notional_usd"] == pytest.approx(8_000.0)
    assert pos["MED"]["concave_child_clip_usd"] <= 2_000.0
    assert pos["MED"]["concave_slice_count"] >= 4

    # THIN cannot sustain $8,000 concave schedule -> cleanly falls back to adaptive ~$2,000 clip
    assert 1_500.0 <= pos["THIN"]["leg_notional_usd"] <= 2_200.0


# --------------------------------------------------------------------------- 2. Lever 5 clock decoupling & bidirectional squeeze


def test_cexdex_lever5_calendar_squeeze_works_with_settlement_clock_enabled_both_directions(tmp_path: Path) -> None:
    # 09:00 UTC -> 1.0h elapsed after 08:00 UTC 8h CEX settlement, 7.0h remaining (> 3.75h normal window!)
    t_post_settle = _ts_utc(2026, 12, 4, 9, 0)
    next_8h_ms = _ts_utc(2026, 12, 4, 16, 0)

    cfg = cdp.CexDexPaperConfig(
        slot_notional_usd=8_000.0,
        child_clip_usd=2_000.0,
        enable_concave_child_slicing=True,
        enforce_cex_settlement_clock=True,  # Production setting!
        require_funding_interval_match_on_squeeze=True,
        squeeze_funding_apr_threshold=-200.0,
        allow_calendar_normalized_squeeze=True,
        squeeze_mismatch_clip_usd=2_000.0,
        squeeze_post_cex_align_hours=2.0,
        squeeze_basis_stop_guard_bps=-15.0,
        min_persistence_ticks=1,
        use_ewma_entry_gate=False,
        max_payback_hours=60.0,
        min_half_life_to_breakeven_ratio=0.0,
    )
    hl_q = {
        "NORMAL": _q("hyperliquid", "NORMAL", 100.0, 60.0),      # Non-squeeze -> still blocked outside 3.75h window
        "NEGSQ": _q("hyperliquid", "NEGSQ", 100.0, -260.0),      # Negative squeeze -> post-CEX aligned -> ADMITTED!
        "POSSQ": _q("hyperliquid", "POSSQ", 100.0, 260.0),       # Positive squeeze -> post-CEX aligned -> ADMITTED!
    }
    okx_q = {
        "NORMAL": _q("okx", "NORMAL", 100.0, 0.0, interval_h=8.0, next_ms=next_8h_ms),
        "NEGSQ": _q("okx", "NEGSQ", 100.0, 0.0, interval_h=8.0, next_ms=next_8h_ms),
        "POSSQ": _q("okx", "POSSQ", 100.0, 0.0, interval_h=8.0, next_ms=next_8h_ms),
    }
    res = cdp.run_cex_dex_paper_tick(
        None,
        state_dir=tmp_path / "cx_l5",
        cfg=cfg,
        now_ms=t_post_settle,
        hl_quotes=hl_q,
        cex_quotes_by_venue={"okx": okx_q},
        book_fetcher=lambda _v, _s, _c="": _deep_book(100.0),
    )
    pos = res["state"]["positions"]
    assert "NORMAL" not in pos
    assert "NEGSQ" in pos
    assert pos["NEGSQ"]["interval_mismatch_aligned"] is True
    assert pos["NEGSQ"]["leg_notional_usd"] <= 2_000.0
    assert pos["NEGSQ"]["basis_stop_guard_bps"] == pytest.approx(-15.0)
    assert "POSSQ" in pos
    assert pos["POSSQ"]["interval_mismatch_aligned"] is True
    assert pos["POSSQ"]["leg_notional_usd"] <= 2_000.0

    # At 12:30 UTC (4.5h elapsed > 2.0h align window, 3.5h <= 3.75h normal window),
    # misaligned extreme POSITIVE squeeze (+260%) must be rejected by funding_interval_mismatch_squeeze!
    t_misaligned = _ts_utc(2026, 12, 4, 12, 30)
    res_mis = cdp.run_cex_dex_paper_tick(
        None,
        state_dir=tmp_path / "cx_l5_mis",
        cfg=cfg,
        now_ms=t_misaligned,
        hl_quotes={"POSSQ2": _q("hyperliquid", "POSSQ2", 100.0, 260.0)},
        cex_quotes_by_venue={"okx": {"POSSQ2": _q("okx", "POSSQ2", 100.0, 0.0, interval_h=8.0, next_ms=next_8h_ms)}},
        book_fetcher=lambda _v, _s, _c="": _deep_book(100.0),
    )
    assert "POSSQ2" not in res_mis["state"]["positions"]
    rejs = res_mis["state"].get("recent_gate_rejections") or []
    assert any(r.get("symbol") == "POSSQ2" and "funding_interval_mismatch_squeeze" in str(r.get("detail")) for r in rejs)


# --------------------------------------------------------------------------- 3. Discrete settlement accrual


def test_cexdex_discrete_settlement_accrual_hl_1h_and_cex_8h_exact_crossings(tmp_path: Path) -> None:
    t_open = _ts_utc(2026, 12, 4, 8, 5)
    t_same_h = _ts_utc(2026, 12, 4, 8, 50)
    t_two_hl = _ts_utc(2026, 12, 4, 10, 5)
    t_cex_hit = _ts_utc(2026, 12, 4, 16, 5)
    next_16 = _ts_utc(2026, 12, 4, 16, 0)
    next_24 = _ts_utc(2026, 12, 5, 0, 0)

    # Short HL (+87.6% APR = +1 bp/h -> earns $0.80/h on $8k), Long OKX (+43.8% APR = +0.5 bp/h -> pays $3.20 per 8h settlement!)
    hl_apr = 87.6
    cex_apr = 43.8
    cfg = cdp.CexDexPaperConfig(
        slot_notional_usd=8_000.0,
        use_discrete_settlement_accrual=True,
        min_persistence_ticks=1,
        use_ewma_entry_gate=False,
        enforce_cex_settlement_clock=False,
        max_payback_hours=100.0,
        min_half_life_to_breakeven_ratio=0.0,
        min_tick_interval_ms=600_000,
    )
    d = tmp_path / "cx_disc"
    r0 = cdp.run_cex_dex_paper_tick(
        None,
        state_dir=d,
        cfg=cfg,
        now_ms=t_open,
        hl_quotes={"ETH": _q("hyperliquid", "ETH", 100.0, hl_apr)},
        cex_quotes_by_venue={"okx": {"ETH": _q("okx", "ETH", 100.0, cex_apr, interval_h=8.0, next_ms=next_16)}},
        book_fetcher=lambda _v, _s, _c="": _deep_book(100.0),
    )
    assert "ETH" in r0["state"]["positions"]
    assert r0["state"]["positions"]["ETH"]["discrete_settlement_accrual"] is True

    # 08:50 UTC (same hour, 0 HL crossings, 0 CEX crossings) -> exact $0.00 funding even if exit_only omits flag!
    cfg_exit_no_flag = cdp.CexDexPaperConfig(
        slot_notional_usd=8_000.0,
        use_discrete_settlement_accrual=False,
        enforce_cex_settlement_clock=False,
    )
    r1 = cdp.run_cex_dex_paper_tick(
        None,
        state_dir=d,
        cfg=cfg_exit_no_flag,
        now_ms=t_same_h,
        hl_quotes={"ETH": _q("hyperliquid", "ETH", 100.0, hl_apr)},
        cex_quotes_by_venue={"okx": {"ETH": _q("okx", "ETH", 100.0, cex_apr, interval_h=8.0, next_ms=next_16)}},
        book_fetcher=lambda _v, _s, _c="": _deep_book(100.0),
        exit_only=True,
    )
    assert r1["state"]["positions"]["ETH"]["cum_funding_usd"] == pytest.approx(0.0, abs=1e-6)

    # 10:05 UTC (2 HL crossings: 09:00 & 10:00, 0 CEX crossings) -> exact +2 * $0.80 = +$1.60!
    r2 = cdp.run_cex_dex_paper_tick(
        None,
        state_dir=d,
        cfg=cfg,
        now_ms=t_two_hl,
        hl_quotes={"ETH": _q("hyperliquid", "ETH", 100.0, hl_apr)},
        cex_quotes_by_venue={"okx": {"ETH": _q("okx", "ETH", 100.0, cex_apr, interval_h=8.0, next_ms=next_16)}},
        book_fetcher=lambda _v, _s, _c="": _deep_book(100.0),
    )
    assert r2["state"]["positions"]["ETH"]["cum_funding_usd"] == pytest.approx(1.60, abs=1e-3)

    # 16:05 UTC (6 more HL crossings: 11..16 -> +$4.80; 1 CEX 8h crossing at 16:00 -> -$3.20; total = +$1.60 + $4.80 - $3.20 = +$3.20!)
    r3 = cdp.run_cex_dex_paper_tick(
        None,
        state_dir=d,
        cfg=cfg,
        now_ms=t_cex_hit,
        hl_quotes={"ETH": _q("hyperliquid", "ETH", 100.0, hl_apr)},
        cex_quotes_by_venue={"okx": {"ETH": _q("okx", "ETH", 100.0, cex_apr, interval_h=8.0, next_ms=next_24 + 500)}},
        book_fetcher=lambda _v, _s, _c="": _deep_book(100.0),
    )
    assert r3["state"]["positions"]["ETH"]["cum_funding_usd"] == pytest.approx(3.20, abs=1e-3)


def test_scheduler_cli_and_risk_monitor_wire_discrete_settlement_flag(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("HL_CEX_DEX_DISCRETE_SETTLEMENT", raising=False)
    jobs = {j.name: j for j in build_job_specs()}
    cx_cmd = jobs["cex_dex_paper"].build_command(Path("/app"), tmp_path, False)
    assert "--use-discrete-settlement-accrual" in cx_cmd

    crm_cmds = dict(crm.build_sleeve_commands(Path("/app"), tmp_path / "paper"))
    assert "--use-discrete-settlement-accrual" in crm_cmds["cex_dex_paper"]

    captured: dict[str, Any] = {}

    def fake_tick(_client: Any, *, state_dir: Path, cfg: cdp.CexDexPaperConfig, exit_only: bool = False) -> dict[str, Any]:
        captured["cfg"] = cfg
        return {"status": "ok", "state": {"equity_usd": 100_000.0, "positions": {}}}

    monkeypatch.setattr(cdp, "run_cex_dex_paper_tick", fake_tick)
    res = CliRunner().invoke(
        cx_cli.app,
        ["--state-dir", str(tmp_path / "cx_cli"), "--use-discrete-settlement-accrual"],
    )
    assert res.exit_code == 0, res.output
    assert captured["cfg"].use_discrete_settlement_accrual is True


# --------------------------------------------------------------------------- 4. Counterfactual all_spread_rates parity


def test_cexdex_snapshot_persists_all_spread_rates_for_counterfactual_beyond_top40(tmp_path: Path) -> None:
    t0 = _ts_utc(2026, 12, 4, 10, 0)
    data_root = tmp_path / "paper"
    cx_dir = data_root / "hl_cex_dex_paper"
    hl_q = {f"C{i:02d}": _q("hyperliquid", f"C{i:02d}", 100.0, 100.0 - i) for i in range(50)}
    okx_q = {f"C{i:02d}": _q("okx", f"C{i:02d}", 100.0, 0.0) for i in range(50)}

    cfg = cdp.CexDexPaperConfig(
        entry_apr_pct=200.0,  # Keep flat; just produce snapshot.json
        enforce_cex_settlement_clock=False,
    )
    cdp.run_cex_dex_paper_tick(
        None,
        state_dir=cx_dir,
        cfg=cfg,
        now_ms=t0,
        hl_quotes=hl_q,
        cex_quotes_by_venue={"okx": okx_q},
        book_fetcher=lambda _v, _s, _c="": _deep_book(100.0),
    )
    snap = json.loads((cx_dir / "snapshot.json").read_text(encoding="utf-8"))
    assert len(snap["candidates"]) == 40
    assert len(snap["all_spread_rates"]) == 10
    assert any(r["coin"] == "C45" for r in snap["all_spread_rates"])

    # Verify hl_counterfactual harvests the 45th coin (previously truncated!)
    harvested = cf._harvest_current_rates(data_root, min_keep_ms=t0 - 3_600_000)
    c45_key = cf._obs_key("cex_dex_paper", "C45", "okx", dir_tag="short_hl")
    c45_vals = [val for k, _ts, val in harvested if k == c45_key]
    assert len(c45_vals) == 1
    assert c45_vals[0] == pytest.approx(55.0, abs=1e-2)


# --------------------------------------------------------------------------- 5. HIP-3 ewma_24h_apr_at_entry symmetry


def test_hip3_stores_ewma_24h_apr_at_entry_and_seeds_ewma_spread(tmp_path: Path) -> None:
    t0 = _ts_utc(2026, 12, 4, 14, 0)
    h3_dir = tmp_path / "hip3_ewma"
    cfg = h3p.Hip3PaperConfig(
        entry_apr_pct=20.0,
        ewma_alpha=0.50,
        min_clean_streak=2,
        min_streak_spacing_hours=1.0,
        block_off_hours_entries=False,
        require_growth_mode=True,
        use_passive_alo=False,
        min_roe_excess_over_reserve_apr_pct=0.0,
        max_payback_hours=60.0,
        min_half_life_to_breakeven_ratio=0.0,
        min_tick_interval_ms=600_000,
    )

    def _mkts(spread_apr: float) -> list[hip3.Hip3BuilderMarket]:
        return [
            hip3.Hip3BuilderMarket(
                "xyz", "TradeXYZ", "xyz:NVDA", "NVDA", 100.0, 100.0, 0.0,
                spread_apr / (cds.HOURS_PER_YEAR * 100.0), spread_apr,
                10_000_000.0, 5_000_000.0, False, 20, growth_mode=True,
            ),
            hip3.Hip3BuilderMarket(
                "io", "IO", "io:NVDA", "NVDA", 100.0, 100.0, 0.0,
                0.0, 0.0,
                10_000_000.0, 5_000_000.0, False, 20, growth_mode=True,
            ),
        ]

    # Tick 1: spread = 24% -> ewma = 24%, streak = 1 (< 2)
    h3p.run_hip3_paper_tick(
        state_dir=h3_dir,
        cfg=cfg,
        now_ms=t0,
        markets=_mkts(24.0),
        book_fetcher=lambda _s: _deep_book(100.0),
    )
    # Tick 2 (+4h, the interval ewma_alpha is set for): ewma = 0.5*60 + 0.5*24 = 42%, streak = 2 -> OPENS!
    r2 = h3p.run_hip3_paper_tick(
        state_dir=h3_dir,
        cfg=cfg,
        now_ms=t0 + 4 * 3_600_000,
        markets=_mkts(60.0),
        book_fetcher=lambda _s: _deep_book(100.0),
    )
    pos = r2["state"]["positions"]["NVDA"]
    assert pos["entry_spread_apr_pct"] == pytest.approx(60.0)
    assert pos["ewma_24h_apr_at_entry"] == pytest.approx(42.0, abs=0.1)
    assert pos["ewma_spread_apr_pct"] == pytest.approx(42.0, abs=0.1)


# --------------------------------------------------------------------------- 6. Codex review regressions


def test_okx_next_funding_time_normalized_for_entry_window_and_lever5(tmp_path: Path) -> None:
    # OKX API sets next_funding_ms = nextFundingTime (00:00 next day) when upcoming fundingTime is 16:00!
    # At 14:00 UTC, raw (00:00 - 14:00) = 10h, but upcoming settlement is 2.0h away (<= 3.75h -> ALLOWED!).
    t_14 = _ts_utc(2026, 12, 4, 14, 0)
    okx_following_settle = _ts_utc(2026, 12, 5, 0, 0)  # 10h away (upcoming is 16:00 = 2h away)

    cfg = cdp.CexDexPaperConfig(
        slot_notional_usd=8_000.0,
        enforce_cex_settlement_clock=True,
        min_persistence_ticks=1,
        use_ewma_entry_gate=False,
        max_payback_hours=60.0,
        min_half_life_to_breakeven_ratio=0.0,
    )
    res = cdp.run_cex_dex_paper_tick(
        None,
        state_dir=tmp_path / "cx_okx_norm",
        cfg=cfg,
        now_ms=t_14,
        hl_quotes={"SOL": _q("hyperliquid", "SOL", 100.0, 50.0)},
        cex_quotes_by_venue={"okx": {"SOL": _q("okx", "SOL", 100.0, 0.0, interval_h=8.0, next_ms=okx_following_settle)}},
        book_fetcher=lambda _v, _s, _c="": _deep_book(100.0),
    )
    assert "SOL" in res["state"]["positions"]


def test_legacy_continuous_position_preserves_mode_and_long_gap_caps_both_legs_equally(tmp_path: Path) -> None:
    # 1. Pre-existing legacy position (no discrete_settlement_accrual key) must keep continuous accrual
    #    even when deployed config sets use_discrete_settlement_accrual=True -> no double-booked CEX coupon!
    t_prev = _ts_utc(2026, 12, 4, 15, 40)
    t_after = _ts_utc(2026, 12, 4, 16, 10)  # +0.5h across 16:00 UTC boundary
    d_leg = tmp_path / "cx_legacy_cont"
    d_leg.mkdir(parents=True, exist_ok=True)
    (d_leg / "state.json").write_text(
        json.dumps(
            {
                "starting_capital_usd": 100_000.0,
                "equity_usd": 100_000.0,
                "free_cash_usd": 92_000.0,
                "last_tick_ms": t_prev,
                "positions": {
                    "ETH": {
                        "coin": "ETH",
                        "cex_venue": "okx",
                        "cex_raw_symbol": "ETH-USDT-SWAP",
                        "hl_sign": -1.0,
                        "leg_notional_usd": 8_000.0,
                        "hl_notional_usd": 8_000.0,
                        "cex_notional_usd": 8_000.0,
                        "hl_margin_usd": 4_000.0,
                        "cex_margin_usd": 4_000.0,
                        "margin_locked_usd": 8_000.0,
                        "last_hl_px": 100.0,
                        "last_cex_px": 100.0,
                        "entry_spread_apr_pct": 43.8,
                        "live_spread_apr_pct": 43.8,
                        "ewma_spread_apr_pct": 43.8,
                        "cum_cost_usd": 4.0,
                        "cum_funding_usd": 3.0667,
                        "cum_basis_mtm_usd": 0.0,
                        "hours_held": 7.67,
                        "opened_ms": _ts_utc(2026, 12, 4, 8, 0),
                        "last_accrual_ms": t_prev,
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    cfg_disc = cdp.CexDexPaperConfig(
        slot_notional_usd=8_000.0,
        use_discrete_settlement_accrual=True,
        enforce_cex_settlement_clock=False,
        min_tick_interval_ms=600_000,
    )
    # Both legs at identical 43.8% APR (0.5 bp/h) -> continuous 0.5h net funding = $0.00 (no phantom -$3.20 spike!)
    r_leg = cdp.run_cex_dex_paper_tick(
        None,
        state_dir=d_leg,
        cfg=cfg_disc,
        now_ms=t_after,
        hl_quotes={"ETH": _q("hyperliquid", "ETH", 100.0, 43.8)},
        cex_quotes_by_venue={"okx": {"ETH": _q("okx", "ETH", 100.0, 43.8, interval_h=8.0, next_ms=_ts_utc(2026, 12, 5, 0, 0))}},
        book_fetcher=lambda _v, _s, _c="": _deep_book(100.0),
    )
    assert r_leg["state"]["positions"]["ETH"]["cum_funding_usd"] == pytest.approx(3.0667, abs=1e-3)

    # 2. Discrete position after a 32-hour outage (Day 1 08:05 -> Day 2 16:05, capped at 24h):
    #    Shared capped window [Day 1 16:05, Day 2 16:05] counts 24 HL crossings (24h) and 3 CEX 8h crossings (24h).
    #    Equal $8k legs with identical constant settled funding of 1 bp/h must cancel to exact $0.00 net funding!
    t_open = _ts_utc(2026, 12, 4, 8, 5)
    t_pre_gap = _ts_utc(2026, 12, 4, 8, 25)
    t_gap = _ts_utc(2026, 12, 5, 16, 25)  # 32h later (> 24h cap)
    d_gap = tmp_path / "cx_gap_cap"
    cdp.run_cex_dex_paper_tick(
        None,
        state_dir=d_gap,
        cfg=cdp.CexDexPaperConfig(
            slot_notional_usd=8_000.0,
            use_discrete_settlement_accrual=True,
            min_persistence_ticks=1,
            use_ewma_entry_gate=False,
            enforce_cex_settlement_clock=False,
            max_payback_hours=100.0,
            min_half_life_to_breakeven_ratio=0.0,
            min_tick_interval_ms=600_000,
        ),
        now_ms=t_open,
        hl_quotes={"ETH": _q("hyperliquid", "ETH", 100.0, 87.6)},
        cex_quotes_by_venue={"okx": {"ETH": _q("okx", "ETH", 100.0, 0.0, interval_h=8.0, next_ms=_ts_utc(2026, 12, 4, 16, 0))}},
        book_fetcher=lambda _v, _s, _c="": _deep_book(100.0),
    )
    # Before the outage, CEX rate converges to 87.6% (still 08:25 -> 0 crossings)
    cdp.run_cex_dex_paper_tick(
        None,
        state_dir=d_gap,
        cfg=cfg_disc,
        now_ms=t_pre_gap,
        hl_quotes={"ETH": _q("hyperliquid", "ETH", 100.0, 87.6)},
        cex_quotes_by_venue={"okx": {"ETH": _q("okx", "ETH", 100.0, 87.6, interval_h=8.0, next_ms=_ts_utc(2026, 12, 4, 16, 0))}},
        book_fetcher=lambda _v, _s, _c="": _deep_book(100.0),
    )
    r_gap = cdp.run_cex_dex_paper_tick(
        None,
        state_dir=d_gap,
        cfg=cfg_disc,
        now_ms=t_gap,
        hl_quotes={"ETH": _q("hyperliquid", "ETH", 100.0, 87.6)},
        cex_quotes_by_venue={"okx": {"ETH": _q("okx", "ETH", 100.0, 87.6, interval_h=8.0, next_ms=_ts_utc(2026, 12, 6, 0, 0))}},
        book_fetcher=lambda _v, _s, _c="": _deep_book(100.0),
    )
    assert r_gap["state"]["positions"]["ETH"]["cum_funding_usd"] == pytest.approx(0.0, abs=1e-4)


def test_discrete_settlement_uses_historical_settled_coupons_not_post_reset_live_estimate(tmp_path: Path) -> None:
    import httpx

    t_open = _ts_utc(2026, 12, 4, 15, 20)
    t_settle = _ts_utc(2026, 12, 4, 16, 0)
    t_after = _ts_utc(2026, 12, 4, 16, 10)
    next_00 = _ts_utc(2026, 12, 5, 0, 0)

    cfg = cdp.CexDexPaperConfig(
        slot_notional_usd=8_000.0,
        use_discrete_settlement_accrual=True,
        min_persistence_ticks=1,
        use_ewma_entry_gate=False,
        enforce_cex_settlement_clock=False,
        max_payback_hours=100.0,
        min_half_life_to_breakeven_ratio=0.0,
        min_tick_interval_ms=600_000,
    )

    # 1. Live HTTP path: at 16:10 UTC, live OKX quote has ALREADY reset to 0% for the 00:00 cycle,
    #    while historical funding-rate-history reports the actual 16:00 coupon of +0.0008 (8 bps -> -$6.40 for Long OKX)
    #    and Hyperliquid fundingHistory reports +0.0002 (2 bps -> +$1.60 for Short HL).
    #    Net settled funding MUST be +$1.60 - $6.40 = -$4.80 (NEVER $0.00 from post-settlement estimate!).
    def mock_handler(req: httpx.Request) -> httpx.Response:
        if "hyperliquid.xyz" in str(req.url) and req.method == "POST":
            return httpx.Response(200, json=[{"coin": "ETH", "time": t_settle, "fundingRate": "0.0002", "premium": "0.0"}])
        if "/api/v5/public/funding-rate-history" in req.url.path:
            return httpx.Response(
                200,
                json={"code": "0", "data": [{"instId": "ETH-USDT-SWAP", "fundingTime": str(t_settle), "fundingRate": "0.0008"}]},
            )
        return httpx.Response(404)

    d_live = tmp_path / "cx_hist_live"
    cdp.run_cex_dex_paper_tick(
        None,
        state_dir=d_live,
        cfg=cfg,
        now_ms=t_open,
        hl_quotes={"ETH": _q("hyperliquid", "ETH", 100.0, 175.2)},  # 2 bp/h
        cex_quotes_by_venue={"okx": {"ETH": _q("okx", "ETH", 100.0, 87.6, interval_h=8.0, next_ms=next_00)}},  # 1 bp/h = 8 bp/8h
        book_fetcher=lambda _v, _s, _c="": _deep_book(100.0),
    )
    with httpx.Client(transport=httpx.MockTransport(mock_handler)) as client:
        r_live = cdp.run_cex_dex_paper_tick(
            client,
            state_dir=d_live,
            cfg=cfg,
            now_ms=t_after,
            hl_quotes={"ETH": _q("hyperliquid", "ETH", 100.0, 0.0)},  # Post-settlement reset to 0%!
            cex_quotes_by_venue={"okx": {"ETH": _q("okx", "ETH", 100.0, 0.0, interval_h=8.0, next_ms=next_00)}},
            book_fetcher=lambda _v, _s, _c="": _deep_book(100.0),
        )
    assert r_live["state"]["positions"]["ETH"]["cum_funding_usd"] == pytest.approx(1.60 - 6.40, abs=1e-3)

    # 2. Offline fallback (no HTTP client): even when 16:10 live quotes reset to 0%, pre-settlement
    #    persisted rates (2 bp HL + 8 bp OKX from 15:20) book exact -$4.80 instead of $0.00!
    d_off = tmp_path / "cx_hist_offline"
    cdp.run_cex_dex_paper_tick(
        None,
        state_dir=d_off,
        cfg=cfg,
        now_ms=t_open,
        hl_quotes={"ETH": _q("hyperliquid", "ETH", 100.0, 175.2)},
        cex_quotes_by_venue={"okx": {"ETH": _q("okx", "ETH", 100.0, 87.6, interval_h=8.0, next_ms=next_00)}},
        book_fetcher=lambda _v, _s, _c="": _deep_book(100.0),
    )
    r_off = cdp.run_cex_dex_paper_tick(
        None,
        state_dir=d_off,
        cfg=cfg,
        now_ms=t_after,
        hl_quotes={"ETH": _q("hyperliquid", "ETH", 100.0, 0.0)},
        cex_quotes_by_venue={"okx": {"ETH": _q("okx", "ETH", 100.0, 0.0, interval_h=8.0, next_ms=next_00)}},
        book_fetcher=lambda _v, _s, _c="": _deep_book(100.0),
    )
    assert r_off["state"]["positions"]["ETH"]["cum_funding_usd"] == pytest.approx(1.60 - 6.40, abs=1e-3)

