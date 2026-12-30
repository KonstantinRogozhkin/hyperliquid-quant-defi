"""Regression tests for Audit Problems #1 (Pendle Boros YU) and #4 (Micro-Alpha :00 Settlement + Scheduler)."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

import httpx
import pytest
from typer.testing import CliRunner

from hl_quant import cross_dex_scanner as cds
from hl_quant import hl_boros_fixed_funding as boros
from hl_quant import hl_boros_paper as bp
from hl_quant import hl_micro_alpha_paper as mapaper
from hl_quant import scheduler
from tests.micro_alpha_patching import patch_micro_alpha


def _load_cli_module(rel_path: str, mod_name: str):
    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location(mod_name, root / rel_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# Problem #1: Pendle Boros YU
# ---------------------------------------------------------------------------


def test_fetch_gate_funding_apr_pct_parses_and_falls_back_gracefully() -> None:
    def _handler(request: httpx.Request) -> httpx.Response:
        if "gateio.ws" in str(request.url):
            return httpx.Response(
                200,
                json=[
                    {"name": "BTC_USDT", "funding_rate": "0.0001", "funding_interval": 28800},
                    {"name": "ETH_USDT", "funding_rate": None, "funding_rate_indicative": "-0.0002"},
                    {"name": "DEAD_USDT", "funding_rate": "0.001", "in_delisting": True},
                    {"name": "BTC_USD", "funding_rate": "0.001"},
                ],
            )
        return httpx.Response(404)

    with httpx.Client(transport=httpx.MockTransport(_handler)) as client:
        out = boros.fetch_gate_funding_apr_pct(client)

    assert out["BTC"] == pytest.approx(0.0001 * 3 * 365 * 100, rel=1e-4)
    assert out["ETH"] == pytest.approx(-0.0002 * 3 * 365 * 100, rel=1e-4)
    assert "DEAD" not in out
    assert len(out) == 2

    def _err_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(500)

    with httpx.Client(transport=httpx.MockTransport(_err_handler)) as err_client:
        assert boros.fetch_gate_funding_apr_pct(err_client) == {}


def test_parse_boros_market_overrides_contaminated_or_missing_gate_spread_float() -> None:
    hl_q = {
        "ETH": cds.DexMarketQuote(
            dex="hyperliquid",
            coin="ETH",
            raw_symbol="ETH",
            mark_px=3_000.0,
            funding_rate_h=10.0 / 100.0 / 8760.0,
            funding_apr_pct=10.0,
            day_vol_usd=1e9,
            oi_usd=1e9,
            spread_bps=None,
        )
    }
    gate_q = {"ETH": 4.0}  # spread_float = 10.0 - 4.0 = 6.0%

    raw_contaminated: dict[str, Any] = {
        "marketId": 42,
        "tokenId": 3,
        "imData": {"name": "Hyperliquid ETH - Gate ETHUSDT", "symbol": "HL-GATE-ETH", "maturity": 1_900_000_000},
        "metadata": {"underlyingSymbol": "ETH", "isSpreadMarket": True},
        "data": {
            "timeToMaturity": 30 * 86_400,
            "markApr": 0.02,
            "midApr": 0.02,
            "floatingApr": 0.098,  # 9.8% (contaminated by solo-HL 10.0%, |9.8 - 10.0| = 0.2 < 0.75)
            "bestBid": 0.02,  # 2.0%
            "bestAsk": 0.03,  # 3.0%
            "notionalOI": 500_000.0,
            "volume24h": 100_000.0,
        },
    }
    parsed = boros.parse_boros_market(raw_contaminated, hl_quotes=hl_q, gate_quotes=gate_q)
    assert parsed is not None
    assert parsed.is_spread_market is True
    assert parsed.floating_reference_source == "hl_minus_gate_live"
    assert parsed.spread_floating_apr_pct == pytest.approx(6.0)
    assert parsed.floating_apr_pct == pytest.approx(6.0)
    assert parsed.fixed_minus_float_bid_pct == pytest.approx(2.0 - 6.0)
    assert parsed.float_minus_fixed_ask_pct == pytest.approx(6.0 - 3.0)

    # Missing floatingApr on HL-GATE spread market also uses live HL - Gate
    raw_missing = {
        **raw_contaminated,
        "data": {**raw_contaminated["data"], "floatingApr": None},
    }
    parsed_missing = boros.parse_boros_market(raw_missing, hl_quotes=hl_q, gate_quotes=gate_q)
    assert parsed_missing is not None
    assert parsed_missing.floating_reference_source == "hl_minus_gate_live"
    assert parsed_missing.floating_apr_pct == pytest.approx(6.0)

    # Clean Boros spread floatingApr (already 6.2%, not near solo-HL 10.0%) keeps boros_api source
    raw_clean = {
        **raw_contaminated,
        "data": {**raw_contaminated["data"], "floatingApr": 0.062},
    }
    parsed_clean = boros.parse_boros_market(raw_clean, hl_quotes=hl_q, gate_quotes=gate_q)
    assert parsed_clean is not None
    assert parsed_clean.floating_reference_source == "boros_api"
    assert parsed_clean.spread_floating_apr_pct == pytest.approx(6.0)
    assert parsed_clean.floating_apr_pct == pytest.approx(6.2)


def test_boros_paper_signed_edge_spread_ewma_cost_gate_and_limit_exit(tmp_path: Path) -> None:
    t0 = 1_770_000_000_000
    snap_open = {
        "observed_at_ms": t0,
        "markets": [
            {
                "market_id": 77,
                "name": "Hyperliquid ETH - Gate ETHUSDT",
                "symbol": "HL-GATE-ETH",
                "underlying": "ETH",
                "is_spread_market": True,
                "is_hyperliquid": True,
                "days_to_maturity": 40.0,
                "mark_apr_pct": 6.79,
                "mid_apr_pct": 6.79,
                "best_bid_apr_pct": 5.50,
                "best_ask_apr_pct": 6.79,
                "floating_apr_pct": 10.41,
                "spread_floating_apr_pct": 10.41,
                "floating_reference_source": "hl_minus_gate_live",
                "hl_ewma_7d_floating_apr_pct": 15.0,
                "gate_ewma_7d_floating_apr_pct": 4.59,
                "ewma_7d_floating_apr_pct": 99.0,  # must be ignored in favor of HL_ewma - Gate_ewma = 10.41
                "is_actionable": True,
                "collateral_symbol": "USDT0",
            }
        ],
    }
    cfg = bp.BorosPaperConfig(
        hold_to_maturity=False,
        use_term_ewma_exit_reference=True,
        exit_edge_apr_pct=-3.0,
        exit_confirm_ticks=1,
        exit_inversion_hysteresis_hours=0.0,
        min_hold_hours_before_exit=0.0,
        min_cum_neg_bleed_bps_for_exit=0.0,
        require_exit_beats_cost=True,
        use_limit_exit_order=True,
        min_spread_apr_pct=2.0,
        min_entry_edge_apr_pct=2.0,
        max_payback_ttm_share=0.5,
        max_breakeven_ttm_ratio=0.5,
        min_abs_fixed_apr_pct=1.0,
    )
    res0 = bp.run_boros_paper_tick(state_dir=tmp_path, cfg=cfg, now_ms=t0, snapshot=snap_open)
    assert res0["tick"]["opened_count"] == 1
    pos = res0["state"]["positions"]["77"]
    assert pos["side"] == "long_yu"
    assert pos["is_spread_market"] is True
    assert pos["floating_reference_source"] == "hl_minus_gate_live"
    assert pos["ewma_floating_apr_pct"] == pytest.approx(10.41)
    # Signed edge for long_yu (float=10.41, fixed=6.79) must be +3.62%, never -3.62%
    assert pos["entry_edge_apr_pct"] == pytest.approx(3.62, abs=1e-2)

    # Tick 1 (+1h): spread EWMA drops slightly below exit_edge (-3.0%): e.g. ref_float=3.5% -> live_edge = -3.29%
    # Remaining term 2.0 days -> expected neg carry = 3.29 * (2/365) * 100 = 1.80 bps <= exit_cost_bps (7.0 bps)
    # require_exit_beats_cost=True MUST block early exit!
    t1 = t0 + 3_600_000
    snap_small_inv = {
        "observed_at_ms": t1,
        "markets": [
            {
                **snap_open["markets"][0],
                "days_to_maturity": 2.0,
                "floating_apr_pct": 3.50,
                "spread_floating_apr_pct": 3.50,
                "hl_ewma_7d_floating_apr_pct": 7.50,
                "gate_ewma_7d_floating_apr_pct": 4.00,  # 7.50 - 4.00 = 3.50 -> live_edge = 3.50 - 6.79 = -3.29%
            }
        ],
    }
    res1 = bp.run_boros_paper_tick(state_dir=tmp_path, cfg=cfg, now_ms=t1, snapshot=snap_small_inv)
    assert res1["tick"]["closed_count"] == 0
    assert "77" in res1["state"]["positions"]

    # Tick 2 (+2h): deeper inversion with longer remaining term (25d) -> 10.0 * (25/365) * 100 = 68.5 bps > 7.0 bps
    # Should exit now, and exit cost should reflect use_limit_exit_order=True:
    # 0.5 * 9.0 + 0.25 * 10.0 = 7.0 bps -> $5000 * 7.0e-4 = $3.50
    t2 = t1 + 3_600_000
    snap_deep_inv = {
        "observed_at_ms": t2,
        "markets": [
            {
                **snap_open["markets"][0],
                "days_to_maturity": 25.0,
                "floating_apr_pct": -3.21,
                "spread_floating_apr_pct": -3.21,
                "hl_ewma_7d_floating_apr_pct": 0.79,
                "gate_ewma_7d_floating_apr_pct": 4.00,  # -3.21 - 6.79 = -10.0%
            }
        ],
    }
    res2 = bp.run_boros_paper_tick(state_dir=tmp_path, cfg=cfg, now_ms=t2, snapshot=snap_deep_inv)
    assert res2["tick"]["closed_count"] == 1
    close_tr = [t for t in res2["trades"] if t["action"] == "CLOSE"][0]
    assert close_tr["reason"].startswith("edge_inverted(")
    assert close_tr["cost_usd"] == pytest.approx(3.50, abs=1e-4)


def test_run_hl_boros_paper_tick_cli_defaults(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    mod = _load_cli_module("scripts/analytics/run_hl_boros_paper_tick.py", "run_hl_boros_paper_tick_audit")
    captured: dict[str, Any] = {}

    def _fake_tick(**kwargs):
        captured["cfg"] = kwargs["cfg"]
        return {"status": "duplicate_hour_skipped", "tick": {"ts_ms": 1}}

    monkeypatch.setattr(mod.bp, "run_boros_paper_tick", _fake_tick)
    monkeypatch.setattr(mod, "_load_dotenv", lambda _p: None)
    res = CliRunner().invoke(mod.app, ["--state-dir", str(tmp_path)])
    assert res.exit_code == 0, res.output
    cfg: bp.BorosPaperConfig = captured["cfg"]
    assert cfg.hold_to_maturity is True
    assert cfg.use_term_ewma_exit_reference is True
    assert cfg.floating_ewma_tau_hours == pytest.approx(72.0)
    assert cfg.exit_edge_apr_pct == pytest.approx(-2.0)
    assert cfg.exit_inversion_hysteresis_hours == pytest.approx(12.0)
    assert cfg.max_payback_ttm_share == pytest.approx(0.40)
    assert cfg.min_locked_roe_excess_over_tier0_pct == pytest.approx(3.0)
    assert cfg.enable_idle_cash_sweep is True
    assert cfg.require_exit_beats_cost is True
    assert cfg.min_hold_hours_before_exit == pytest.approx(48.0)
    assert cfg.min_cum_neg_bleed_bps_for_exit == pytest.approx(9.5)
    assert cfg.use_limit_exit_order is True
    assert cfg.min_abs_fixed_apr_pct == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# Problem #4: Micro-Alpha :00 Settlement + Fail-Closed Beta Hedge + Scheduler
# ---------------------------------------------------------------------------


def _make_micro_snap(ts_ms: int, coin: str = "PEPE", beta_btc: float = 1.4) -> dict[str, Any]:
    return {
        "observed_at_ms": ts_ms,
        "funding_micro": [
            {
                "coin": coin,
                "mark_px": 0.01,
                "open_interest_usd": 25_000_000.0,
                "funding_hourly_bps": 22.0,
                "receiver_side": "short",
                "net_capture_1m_bps": 18.0,
                "net_capture_5m_bps": 20.0,
                "beta_btc": beta_btc,
            }
        ],
        "liq_walls": [],
    }


def test_micro_alpha_fail_closed_beta_hedge_skips_when_hedge_missing_or_zero_beta(tmp_path: Path) -> None:
    ts_ms = 1_770_002_100_000  # :55
    ts_ms = (ts_ms // 3_600_000) * 3_600_000 + 55 * 60_000
    cfg = mapaper.MicroAlphaPaperConfig(
        enforce_settlement_entry_window=True,
        settlement_beta_hedge=True,
        settlement_hedge_coin="BTC",
        settlement_min_capture_1m_bps=5.0,
        settlement_min_capture_5m_bps=5.0,
    )

    # 1. Missing BTC mark price -> MUST skip (never open unhedged!)
    res_no_hedge = mapaper.run_micro_alpha_paper_tick(
        state_dir=tmp_path / "no_hedge",
        cfg=cfg,
        now_ms=ts_ms,
        snapshot=_make_micro_snap(ts_ms, "PEPE", beta_btc=1.4),
        live_marks={"PEPE": 0.01},  # no BTC!
        live_funding_hourly_bps={"PEPE": 22.0},
    )
    assert res_no_hedge["state"]["settlement_positions"] == {}
    assert res_no_hedge["trades"] == []

    # 2. Zero beta -> MUST skip (never open unhedged!)
    res_zero_beta = mapaper.run_micro_alpha_paper_tick(
        state_dir=tmp_path / "zero_beta",
        cfg=cfg,
        now_ms=ts_ms,
        snapshot=_make_micro_snap(ts_ms, "PEPE", beta_btc=0.0),
        live_marks={"PEPE": 0.01, "BTC": 90_000.0},
        live_funding_hourly_bps={"PEPE": 22.0, "BTC": 1.0},
    )
    assert res_zero_beta["state"]["settlement_positions"] == {}
    assert res_zero_beta["trades"] == []

    # 3. Blocked coin -> MUST skip
    cfg_blocked = mapaper.MicroAlphaPaperConfig(
        enforce_settlement_entry_window=True,
        settlement_beta_hedge=True,
        settlement_blocked_coins=("PEPE",),
    )
    res_blocked = mapaper.run_micro_alpha_paper_tick(
        state_dir=tmp_path / "blocked",
        cfg=cfg_blocked,
        now_ms=ts_ms,
        snapshot=_make_micro_snap(ts_ms, "PEPE", beta_btc=1.4),
        live_marks={"PEPE": 0.01, "BTC": 90_000.0},
        live_funding_hourly_bps={"PEPE": 22.0, "BTC": 1.0},
    )
    assert res_blocked["state"]["settlement_positions"] == {}

    # 4. Valid live_betas clamped to [0.5, 2.5] -> opens beta-hedged position
    res_ok = mapaper.run_micro_alpha_paper_tick(
        state_dir=tmp_path / "ok",
        cfg=cfg,
        now_ms=ts_ms,
        snapshot=_make_micro_snap(ts_ms, "PEPE", beta_btc=1.0),
        live_marks={"PEPE": 0.01, "BTC": 90_000.0},
        live_funding_hourly_bps={"PEPE": 22.0, "BTC": 1.0},
        live_betas={"PEPE": 4.2},  # clamped to 2.5
    )
    spos = res_ok["state"]["settlement_positions"]["PEPE"]
    assert spos["beta_hedged"] is True
    assert spos["hedge_coin"] == "BTC"
    assert spos["hedge_notional_usd"] == pytest.approx(cfg.settlement_slot_notional_usd * 2.5)


def test_run_hl_micro_alpha_paper_tick_cli_defaults_and_scheduler(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    mod = _load_cli_module("scripts/analytics/run_hl_micro_alpha_paper_tick.py", "run_hl_micro_alpha_audit")
    captured: dict[str, Any] = {}

    monkeypatch.setattr(mod, "_load_dotenv", lambda _p: None)
    patch_micro_alpha(monkeypatch, "_fetch_live_hl_marks_and_funding", lambda: ({}, {}), cli=mod)
    patch_micro_alpha(monkeypatch, "_fetch_live_hl_market_context", lambda: ({}, {}, {}, {}), cli=mod)
    patch_micro_alpha(monkeypatch, "_fetch_settled_funding_bps_for_open_positions", lambda *_a, **_kw: {}, cli=mod)
    patch_micro_alpha(monkeypatch, "_extract_snapshot_coins", lambda *_a, **_kw: [], cli=mod)
    patch_micro_alpha(monkeypatch, "_fetch_live_betas", lambda *_a, **_kw: {}, cli=mod)

    def _fake_tick(**kwargs):
        captured["cfg"] = kwargs["cfg"]
        return {"status": "duplicate_hour_skipped", "tick": {"ts_ms": 1}}

    patch_micro_alpha(monkeypatch, "run_micro_alpha_paper_tick", _fake_tick)
    res = CliRunner().invoke(mod.app, ["--state-dir", str(tmp_path)])
    assert res.exit_code == 0, res.output
    cfg: mapaper.MicroAlphaPaperConfig = captured["cfg"]
    assert cfg.enforce_settlement_entry_window is True
    assert cfg.settlement_beta_hedge is True
    assert cfg.settlement_max_hold_minutes == pytest.approx(25.0)
    assert cfg.settlement_post_hour_max_minutes == pytest.approx(20.0)
    assert cfg.min_tick_interval_ms == 120_000

    # Verify scheduler JobSpec for micro_alpha_paper
    jobs = {j.name: j for j in scheduler.build_job_specs()}
    ma = jobs["micro_alpha_paper"]
    assert ma.minutes == (1, 5, 15, 56)
    assert ma.cron_expr == "1,5,15,56 * * * *"
    assert ma.second_for_minute(56) == 30
    assert ma.second_for_minute(1) == 0
    assert ma.second_for_minute(5) == 0
    assert ma.second_for_minute(15) == 0
    assert ":56:30,:01:00,:05:00,:15:00" in ma.description
