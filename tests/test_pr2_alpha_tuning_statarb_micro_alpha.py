from __future__ import annotations

from datetime import datetime, timezone
import importlib.util
import math
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pytest
from typer.testing import CliRunner

from hl_quant import hl_micro_alpha_paper as mapaper
from hl_quant import hl_stat_arb_paper as sa
from hl_quant.hl_telemetry_diagnostics import normalize_gate_reason
from tests.micro_alpha_patching import patch_micro_alpha


def _ts_utc(y: int, m: int, d: int, hh: int, mm: int, ss: int = 0) -> int:
    return int(datetime(y, m, d, hh, mm, ss, tzinfo=timezone.utc).timestamp() * 1000)


def _load_cli_module(rel_path: str, name: str):
    root = Path(__file__).resolve().parents[1]
    path = root / rel_path
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _stationary_oscillation(base: float, amp: float, n: int) -> list[float]:
    return [base * (1.0 + (amp if i % 2 == 0 else -amp)) for i in range(n)]


def test_stat_arb_z_hook_confirmation_rejects_falling_knife_and_accepts_reversal(tmp_path: Path) -> None:
    """PR #2: z-hook blocks expanding |z| falling knives and admits same-sign reversal hooks; ETH/BTC kept, PENDLE/ENA removed."""
    assert ("ETH", "BTC") in sa.DEFAULT_PAIRS
    assert ("PENDLE", "ENA") not in sa.DEFAULT_PAIRS
    assert sa.COIN_CLUSTERS["ENA"] == "synthetic_usd"
    assert sa.pair_cluster("PENDLE", "ENA") == "defi+synthetic_usd"
    assert normalize_gate_reason("z_hook_unconfirmed") == "timing_gate"

    t0 = 1_796_000_000_000
    # Pair 1 (ETH/BTC): previous bar spiked to ~-2.8z, current bar hooked back toward mean to ~-2.25z (same sign, d|z| < 0)
    eth_hook = _stationary_oscillation(3000.0, 0.004, 58) + [3000.0 * 0.988, 3000.0 * 0.990]
    btc_flat = [90_000.0 for _ in range(60)]

    # Pair 2 (AVAX/DOT): previous bar calm (~0.0z), current bar violently drops to ~-2.4z (d|z| >> 0 falling knife!)
    avax_knife = _stationary_oscillation(30.0, 0.004, 59) + [30.0 * 0.9895]
    dot_flat = [7.0 for _ in range(60)]

    # Pair 3 (ARB/OP): previous bar was positive (+0.8z), current bar flips sharply negative (-2.3z) -> no same-sign hook
    arb_flip = _stationary_oscillation(1.0, 0.004, 58) + [1.0035, 0.9895]
    op_flat = [2.0 for _ in range(60)]

    closes = {
        "ETH": eth_hook,
        "BTC": btc_flat,
        "AVAX": avax_knife,
        "DOT": dot_flat,
        "ARB": arb_flip,
        "OP": op_flat,
    }
    books = {
        c: ([(closes[c][-1] * 0.9999, 50_000.0)], [(closes[c][-1] * 1.0001, 50_000.0)])
        for c in closes
    }
    cfg = sa.StatArbPaperConfig(
        entry_z=2.0,
        max_entry_z=3.0,
        stop_z=3.1,
        require_z_hook_confirmation=True,
        max_entry_z_accel=0.0,
        enable_stationarity_filter=False,
        enable_breakout_divergence_filter=False,
        min_tp_cost_mult=1.0,
    )
    res = sa.run_stat_arb_paper_tick(
        None,
        state_dir=tmp_path / "sa_hook",
        cfg=cfg,
        now_ms=t0,
        pairs=(("ETH", "BTC"), ("AVAX", "DOT"), ("ARB", "OP")),
        candle_closes=closes,
        live_marks={c: closes[c][-1] for c in closes},
        l2_books=books,
    )
    pos = res["state"]["positions"]
    assert "ETH/BTC" in pos
    assert "AVAX/DOT" not in pos
    assert "ARB/OP" not in pos

    sigs = {s["pair"]: s for s in res["signals"]}
    assert sigs["ETH/BTC"]["prev_zscore"] is not None
    assert sigs["ETH/BTC"]["z_delta_abs"] <= 0.0
    assert sigs["AVAX/DOT"]["z_delta_abs"] > 0.0

    rejs = res["state"].get("recent_gate_rejections") or []
    assert any(r.get("symbol") == "AVAX/DOT" and r.get("reason_raw") == "z_hook_unconfirmed" for r in rejs)
    assert any(r.get("symbol") == "ARB/OP" and r.get("reason_raw") == "z_hook_unconfirmed" for r in rejs)
    assert res["state"]["gate_rejections"].get("timing_gate", 0) >= 2


def test_stat_arb_strict_adverse_leg_breakout_closes_dual_crash_loophole(tmp_path: Path) -> None:
    """PR #2: max_leg_breakout_z (2.3 < stop_z 3.1) blocks dual-leg crash where faded leg dumps even if hedge leg also moves > 1sigma."""
    t0 = 1_796_000_000_000
    # Simulate market-wide liquidation selloff (live AVAX/DOT & ARB/OP case):
    # Both legs crash over last 6 bars (AVAX ~ -4sigma, DOT ~ -2sigma -> abs(b_zb) >= 1.0!).
    # Old check required abs(b_zb) < 1.0 and let this trade open into a liquidation cascade!
    rng = np.random.default_rng(7)
    base_avax = [35.0 * (1.0 + (0.003 if i % 2 == 0 else -0.003)) for i in range(54)]
    base_dot = [7.0 * (1.0 + (0.003 if i % 2 == 0 else -0.003)) for i in range(54)]
    # Last 6 bars: AVAX dumps -1.8%/bar, DOT dumps -1.0%/bar -> AVAX/DOT z < -2.0 AND both legs < -1.5sigma
    crash_avax = [base_avax[-1] * (0.982 ** k) for k in range(1, 7)]
    crash_dot = [base_dot[-1] * (0.990 ** k) for k in range(1, 7)]
    avax_s = base_avax + crash_avax
    dot_s = base_dot + crash_dot

    bza, bzb = sa.compute_single_leg_breakout_divergence(avax_s, dot_s, window_bars=6, lookback_bars=60)
    assert bza <= -2.3
    assert abs(bzb) >= 1.0  # Confirms dual-leg crash where old abs(other) < 1.0 loophole failed

    # Calm ETH/BTC pair with clean z-hook should still open cleanly
    eth_s = _stationary_oscillation(3000.0, 0.004, 58) + [3000.0 * 0.988, 3000.0 * 0.990]
    btc_s = [90_000.0 * (1.0 + float(rng.normal(0.0, 0.0002))) for _ in range(60)]

    closes = {"AVAX": avax_s, "DOT": dot_s, "ETH": eth_s, "BTC": btc_s}
    books = {
        c: ([(closes[c][-1] * 0.9999, 50_000.0)], [(closes[c][-1] * 1.0001, 50_000.0)])
        for c in closes
    }
    cfg = sa.StatArbPaperConfig(
        entry_z=2.0,
        max_entry_z=0.0,
        stop_z=3.1,
        enable_breakout_divergence_filter=True,
        max_leg_breakout_z=2.3,
        require_z_hook_confirmation=False,
        enable_stationarity_filter=False,
        min_tp_cost_mult=0.0,
    )
    res = sa.run_stat_arb_paper_tick(
        None,
        state_dir=tmp_path / "sa_dual_crash",
        cfg=cfg,
        now_ms=t0,
        pairs=(("AVAX", "DOT"), ("ETH", "BTC")),
        candle_closes=closes,
        live_marks={c: closes[c][-1] for c in closes},
        l2_books=books,
    )
    pos = res["state"]["positions"]
    assert "AVAX/DOT" not in pos
    assert "ETH/BTC" in pos
    rejs = res["state"].get("recent_gate_rejections") or []
    assert any(r.get("symbol") == "AVAX/DOT" and r.get("reason_raw") == "momentum_breakout" for r in rejs)


def test_stat_arb_cli_pr2_alpha_defaults(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    mod = _load_cli_module("scripts/analytics/run_hl_stat_arb_paper_tick.py", "run_hl_sa_pr2_defaults")
    captured: dict[str, Any] = {}
    monkeypatch.setattr(mod, "_resolve_live_tier0_apr_pct", lambda *_a, **_kw: 11.5)

    def _fake_tick(_client, **kwargs):
        captured["cfg"] = kwargs["cfg"]
        return {"status": "ok", "state": {"equity_usd": 100_000.0, "positions": {}}, "trades_this_tick": []}

    monkeypatch.setattr(mod.sa, "run_stat_arb_paper_tick", _fake_tick)
    res = CliRunner().invoke(mod.app, ["--state-dir", str(tmp_path / "sa")])
    assert res.exit_code == 0, res.output
    cfg: sa.StatArbPaperConfig = captured["cfg"]
    assert cfg.max_leg_breakout_z == pytest.approx(2.3)
    assert cfg.max_leg_breakout_z < cfg.stop_z
    assert cfg.require_z_hook_confirmation is True
    assert cfg.max_entry_z_accel == pytest.approx(0.0)
    assert cfg.max_drift_divergence_ann_pct == pytest.approx(35.0)
    assert "HYPE/SOL" in cfg.blacklisted_pairs
    assert "PENDLE/ENA" in cfg.blacklisted_pairs
    assert "ETH/BTC" not in cfg.blacklisted_pairs


def test_micro_alpha_residual_vol_sizing_snr_gate_and_strict_oi_floor(tmp_path: Path) -> None:
    """PR #2: OI >= $10M stays strict, high-rvol memes rejected by SNR or scaled inversely, beta hedge scales proportionally."""
    assert normalize_gate_reason("low_snr") == "spread_gate"
    assert normalize_gate_reason("missing_residual_vol") == "hedge_gate"

    # 1. Verify compute_beta_and_residual_vol_18m_bps on synthetic returns with strictly orthogonal residuals
    btc_rets = {i: (0.01 if i % 2 == 0 else -0.01) for i in range(48)}
    orth_sign = {i: (1.0 if (i // 2) % 2 == 0 else -1.0) for i in range(48)}
    # Low residual noise ETH (exact OLS beta = 0.85, tiny residual noise +/-10 bps/h)
    eth_rets = {i: 0.85 * v + 0.001 * orth_sign[i] for i, v in btc_rets.items()}
    # High residual noise meme TRUMP (exact OLS beta = 0.90, huge idiosyncratic swings +/-250 bps/h)
    trump_rets = {i: 0.90 * v + 0.025 * orth_sign[i] for i, v in btc_rets.items()}
    # Negative beta PAXG (must preserve negative beta for fail-closed handling!)
    paxg_rets = {i: -0.40 * v for i, v in btc_rets.items()}

    beta_eth, rvol_eth = mapaper.compute_beta_and_residual_vol_18m_bps(eth_rets, btc_rets)
    beta_trump, rvol_trump = mapaper.compute_beta_and_residual_vol_18m_bps(trump_rets, btc_rets)
    beta_paxg, rvol_paxg = mapaper.compute_beta_and_residual_vol_18m_bps(paxg_rets, btc_rets)

    assert beta_eth is not None and beta_eth == pytest.approx(0.85, abs=0.05)
    assert rvol_eth is not None and rvol_eth < 15.0
    assert beta_trump is not None and beta_trump == pytest.approx(0.90, abs=0.15)
    assert rvol_trump is not None and rvol_trump > 100.0
    assert beta_paxg is not None and beta_paxg < 0.0
    assert rvol_paxg is None

    # 2. End-to-end tick:
    # - MEME_LOW_OI ($5M OI): MUST still be rejected by strict OI >= $10M floor!
    # - TRUMP (rvol=115 bps, eff_cap=10 bps -> SNR=0.087 < 0.15): rejected by low_snr!
    # - UNMEASURED (missing rvol): rejected by missing_residual_vol (fail-closed)!
    # - XMR (rvol=70 bps, eff_cap=15 bps -> SNR=0.214 >= 0.15): opens at 35/70 = 0.50x ($2,000), BTC hedge = $2,000 * 0.8 = $1,600!
    # - ETH (rvol=20 bps, eff_cap=10 bps -> SNR=0.500 >= 0.15): opens at clamped 1.00x ($4,000), BTC hedge = $4,000 * 0.9 = $3,600!
    t_open = _ts_utc(2026, 12, 3, 12, 56, 30)
    t_close = _ts_utc(2026, 12, 3, 13, 15, 0)
    snap_open = {
        "observed_at_ms": t_open,
        "clusters": [],
        "funding_micro": [
            {
                "coin": "MEME_LOW_OI",
                "mark_px": 1.0,
                "open_interest_usd": 5_000_000.0,
                "funding_hourly_bps": 12.0,
                "receiver_side": "short",
                "net_capture_1m_bps": 20.0,
                "net_capture_5m_bps": 22.0,
            },
            {
                "coin": "TRUMP",
                "mark_px": 10.0,
                "open_interest_usd": 15_000_000.0,
                "funding_hourly_bps": 8.0,
                "receiver_side": "short",
                "net_capture_1m_bps": 12.4,
                "net_capture_5m_bps": 12.4,
            },
            {
                "coin": "UNMEASURED",
                "mark_px": 2.0,
                "open_interest_usd": 20_000_000.0,
                "funding_hourly_bps": 8.0,
                "receiver_side": "short",
                "net_capture_1m_bps": 15.0,
                "net_capture_5m_bps": 15.0,
            },
            {
                "coin": "XMR",
                "mark_px": 200.0,
                "open_interest_usd": 40_000_000.0,
                "funding_hourly_bps": 10.0,
                "receiver_side": "short",
                "net_capture_1m_bps": 17.4,  # 17.4 - 2*0.8*1.5 = 15.0 bps net
                "net_capture_5m_bps": 17.4,
            },
            {
                "coin": "ETH",
                "mark_px": 3000.0,
                "open_interest_usd": 500_000_000.0,
                "funding_hourly_bps": 8.0,
                "receiver_side": "short",
                "net_capture_1m_bps": 12.7,  # 12.7 - 2*0.9*1.5 = 10.0 bps net
                "net_capture_5m_bps": 12.7,
            },
        ],
    }
    cfg = mapaper.MicroAlphaPaperConfig(
        settlement_slot_notional_usd=4_000.0,
        settlement_min_oi_usd=10_000_000.0,
        settlement_min_capture_1m_bps=5.0,
        settlement_min_capture_5m_bps=5.0,
        settlement_min_abs_apr_pct=50.0,
        settlement_use_maker_alo=True,
        settlement_beta_hedge=True,
        enforce_settlement_entry_window=True,
        settlement_max_hold_minutes=25.0,
        settlement_post_hour_max_minutes=20.0,
        settlement_min_post_hour_close_minutes=10.0,
        min_tick_interval_ms=120_000,
        settlement_enable_residual_vol_sizing=True,
        settlement_target_residual_vol_18m_bps=35.0,
        settlement_min_vol_scale=0.25,
        settlement_max_vol_scale=1.0,
        settlement_min_snr=0.15,
        settlement_fail_closed_missing_residual_vol=True,
    )
    state_dir = tmp_path / "ma_pr2"
    r_open = mapaper.run_micro_alpha_paper_tick(
        state_dir=state_dir,
        cfg=cfg,
        now_ms=t_open,
        snapshot=snap_open,
        live_marks={"MEME_LOW_OI": 1.0, "TRUMP": 10.0, "UNMEASURED": 2.0, "XMR": 200.0, "ETH": 3000.0, "BTC": 90_000.0},
        live_funding_hourly_bps={"MEME_LOW_OI": 12.0, "TRUMP": 8.0, "UNMEASURED": 8.0, "XMR": 10.0, "ETH": 8.0, "BTC": 0.0},
        live_betas={"MEME_LOW_OI": 1.0, "TRUMP": 0.8, "UNMEASURED": 1.0, "XMR": 0.8, "ETH": 0.9},
        live_residual_vol_18m_bps={"MEME_LOW_OI": 20.0, "TRUMP": 115.0, "XMR": 70.0, "ETH": 20.0},
    )
    spos = r_open["state"]["settlement_positions"]
    assert set(spos.keys()) == {"XMR", "ETH"}

    # Verify inverse residual-vol sizing and proportional beta hedge
    assert spos["XMR"]["vol_scale"] == pytest.approx(0.50, abs=1e-4)
    assert spos["XMR"]["notional_usd"] == pytest.approx(2_000.0, abs=0.01)
    assert spos["XMR"]["hedge_notional_usd"] == pytest.approx(1_600.0, abs=0.01)
    assert spos["XMR"]["residual_vol_18m_bps"] == pytest.approx(70.0)
    assert spos["XMR"]["snr"] == pytest.approx(15.0 / 70.0, abs=1e-3)

    assert spos["ETH"]["vol_scale"] == pytest.approx(1.00, abs=1e-4)
    assert spos["ETH"]["notional_usd"] == pytest.approx(4_000.0, abs=0.01)
    assert spos["ETH"]["hedge_notional_usd"] == pytest.approx(3_600.0, abs=0.01)
    assert spos["ETH"]["residual_vol_18m_bps"] == pytest.approx(20.0)
    assert spos["ETH"]["snr"] == pytest.approx(10.0 / 20.0, abs=1e-3)

    # ETH has higher SNR (0.50 > 0.214), so ETH must be opened before XMR
    open_order = [t["coin"] for t in r_open["trades"] if t["action"] == "SETTLEMENT_OPEN"]
    assert open_order == ["ETH", "XMR"]

    # Verify all 3 rejections were recorded with accurate reasons
    rejs = r_open["state"].get("recent_gate_rejections") or []
    assert any(r.get("symbol") == "MEME_LOW_OI" and r.get("reason_raw") == "min_oi" for r in rejs)
    assert any(r.get("symbol") == "TRUMP" and r.get("reason_raw") == "low_snr" for r in rejs)
    assert any(r.get("symbol") == "UNMEASURED" and r.get("reason_raw") == "missing_residual_vol" for r in rejs)

    # Close at :15:00 -> verify close trade rows carry vol_scale, residual_vol_18m_bps, snr
    r_close = mapaper.run_micro_alpha_paper_tick(
        state_dir=state_dir,
        cfg=cfg,
        now_ms=t_close,
        snapshot=snap_open,
        live_marks={"XMR": 199.5, "ETH": 2998.0, "BTC": 90_000.0},
        settled_funding_hourly_bps={"XMR": 10.0, "ETH": 8.0, "BTC": 0.0},
    )
    assert r_close["state"]["settlement_positions"] == {}
    close_by_coin = {t["coin"]: t for t in r_close["trades"] if t["action"] == "SETTLEMENT_CLOSE"}
    assert set(close_by_coin.keys()) == {"XMR", "ETH"}
    assert close_by_coin["XMR"]["vol_scale"] == pytest.approx(0.50)
    assert close_by_coin["XMR"]["residual_vol_18m_bps"] == pytest.approx(70.0)
    assert close_by_coin["ETH"]["vol_scale"] == pytest.approx(1.00)
    assert math.isfinite(close_by_coin["ETH"]["snr"])


def test_micro_alpha_cli_pr2_defaults_and_single_pass_rvol_fetch(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    mod = _load_cli_module("scripts/analytics/run_hl_micro_alpha_paper_tick.py", "run_hl_ma_pr2_defaults")

    # 1. Verify _fetch_live_betas populates out_residual_vol_18m_bps in single pass while preserving dict[str, float] return
    btc_rets = {i: (0.01 if i % 2 == 0 else -0.01) for i in range(48)}
    orth_sign = {i: (1.0 if (i // 2) % 2 == 0 else -1.0) for i in range(48)}
    xmr_rets = {i: 0.72 * v + 0.010 * orth_sign[i] for i, v in btc_rets.items()}
    paxg_rets = {i: -0.35 * v for i, v in btc_rets.items()}

    def _fake_candle_returns(_client, coin, _start, _end):
        return {"BTC": btc_rets, "XMR": xmr_rets, "PAXG": paxg_rets}.get(coin, {})

    patch_micro_alpha(monkeypatch, "_fetch_candle_returns", _fake_candle_returns, cli=mod)
    rvols: dict[str, float] = {}
    betas = mod._fetch_live_betas(["XMR", "PAXG"], now_ms=_ts_utc(2026, 12, 3, 12, 56, 30), out_residual_vol_18m_bps=rvols)
    assert betas["XMR"] == pytest.approx(0.72, abs=0.05)
    assert betas["PAXG"] == pytest.approx(-0.35, abs=0.01)
    assert "XMR" in rvols and rvols["XMR"] > 0.0
    assert "PAXG" not in rvols

    # 2. Verify CLI defaults preserve OI >= $10M and enable residual-vol sizing + SNR gate
    captured: dict[str, Any] = {}
    monkeypatch.setattr(mod, "_load_dotenv", lambda _p: None)
    patch_micro_alpha(monkeypatch, "_fetch_live_hl_marks_and_funding", lambda: ({}, {}), cli=mod)
    patch_micro_alpha(monkeypatch, "_fetch_live_hl_market_context", lambda: ({}, {}, {}, {}), cli=mod)
    patch_micro_alpha(monkeypatch, "_fetch_settled_funding_bps_for_open_positions", lambda *_a, **_kw: {}, cli=mod)
    patch_micro_alpha(monkeypatch, "_extract_snapshot_coins", lambda *_a, **_kw: ["XMR"], cli=mod)

    def _fake_fetch_betas(_coins, *, out_residual_vol_18m_bps=None, **_kw):
        if out_residual_vol_18m_bps is not None:
            out_residual_vol_18m_bps["XMR"] = 68.5
        return {"XMR": 0.72}

    patch_micro_alpha(monkeypatch, "_fetch_live_betas", _fake_fetch_betas, cli=mod)

    def _fake_tick(**kwargs):
        captured.update(kwargs)
        return {"status": "duplicate_hour_skipped", "tick": {"ts_ms": 1}}

    patch_micro_alpha(monkeypatch, "run_micro_alpha_paper_tick", _fake_tick)
    res = CliRunner().invoke(mod.app, ["--state-dir", str(tmp_path / "ma")])
    assert res.exit_code == 0, res.output
    cfg: mapaper.MicroAlphaPaperConfig = captured["cfg"]
    assert cfg.settlement_min_oi_usd == pytest.approx(10_000_000.0)
    assert cfg.settlement_enable_residual_vol_sizing is True
    assert cfg.settlement_target_residual_vol_18m_bps == pytest.approx(35.0)
    assert cfg.settlement_min_vol_scale == pytest.approx(0.25)
    assert cfg.settlement_max_vol_scale == pytest.approx(1.0)
    assert cfg.settlement_min_snr == pytest.approx(0.15)
    assert cfg.settlement_fail_closed_missing_residual_vol is True
    assert captured["live_residual_vol_18m_bps"] == {"XMR": 68.5}


def test_stat_arb_preserves_exit_signals_for_retired_open_pair(tmp_path: Path) -> None:
    """Codex P1: open persisted PENDLE/ENA position keeps full stop_z/mean_reverted exit monitoring despite retirement from DEFAULT_PAIRS."""
    import json

    t0 = 1_796_000_000_000
    t1 = t0 + 3_600_000
    state_dir = tmp_path / "sa_retired_exit"
    state_dir.mkdir(parents=True)
    # Seed a persisted open PENDLE/ENA position (Long PENDLE / Short ENA) before retirement deploy
    (state_dir / "state.json").write_text(
        json.dumps(
            {
                "starting_capital_usd": 100_000.0,
                "equity_usd": 100_000.0,
                "free_cash_usd": 90_000.0,
                "margin_locked_usd": 10_000.0,
                "last_tick_ms": t0,
                "positions": {
                    "PENDLE/ENA": {
                        "pair": "PENDLE/ENA",
                        "coin_a": "PENDLE",
                        "coin_b": "ENA",
                        "cluster": "defi+synthetic_usd",
                        "sign_a": 1.0,
                        "notional_a_usd": 10_000.0,
                        "notional_b_usd": 10_000.0,
                        "margin_locked_usd": 10_000.0,
                        "last_px_a": 4.0,
                        "last_px_b": 0.5,
                        "entry_z": -2.2,
                        "cum_cost_usd": 3.0,
                        "cum_pair_pnl_usd": 0.0,
                        "net_pnl_usd": -3.0,
                        "hours_held": 1.0,
                        "opened_ms": t0,
                        "last_accrual_ms": t0,
                    }
                },
            }
        ),
        encoding="utf-8",
    )

    # PENDLE drops sharply vs ENA so spread hits |z| >= 3.1 (stop_z!) even though PENDLE/ENA is NOT in DEFAULT_PAIRS
    pendle_s = _stationary_oscillation(4.0, 0.004, 59) + [4.0 * 0.980]
    ena_s = [0.5 for _ in range(60)]
    closes = {"PENDLE": pendle_s, "ENA": ena_s, "BTC": [90_000.0] * 60}
    books = {c: ([(v[-1] * 0.9999, 50_000.0)], [(v[-1] * 1.0001, 50_000.0)]) for c, v in closes.items()}

    cfg = sa.StatArbPaperConfig(
        stop_z=3.1,
        max_loss_bps=0.0,  # Disable PnL stop so closure MUST come from z-score signal monitoring!
        enable_cointegration_break_exit=False,
        enable_vol_jump_exit=False,
        enable_stationarity_filter=False,
        min_tp_cost_mult=0.0,
    )
    res1 = sa.run_stat_arb_paper_tick(
        None,
        state_dir=state_dir,
        cfg=cfg,
        now_ms=t1,
        pairs=sa.DEFAULT_PAIRS,  # PENDLE/ENA is retired from DEFAULT_PAIRS!
        candle_closes=closes,
        live_marks={c: v[-1] for c, v in closes.items()},
        l2_books=books,
    )
    assert "PENDLE/ENA" not in res1["state"]["positions"]
    close_trades = [t for t in res1["trades_this_tick"] if t["action"] == "CLOSE" and t["pair"] == "PENDLE/ENA"]
    assert len(close_trades) == 1
    assert str(close_trades[0]["reason"]).startswith("stop_z(")
    assert any(s["pair"] == "PENDLE/ENA" and s["zscore"] is not None for s in res1["signals"])

    # Next tick: retired pair must NOT re-open even with an extreme z-score
    res2 = sa.run_stat_arb_paper_tick(
        None,
        state_dir=state_dir,
        cfg=cfg,
        now_ms=t1 + 3_600_000,
        pairs=sa.DEFAULT_PAIRS,
        candle_closes=closes,
        live_marks={c: v[-1] for c, v in closes.items()},
        l2_books=books,
    )
    assert "PENDLE/ENA" not in res2["state"]["positions"]


def test_micro_alpha_unhedged_mode_measures_total_exposure_vol(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Codex P2: --no-beta-hedge measures actual unhedged 18m coin vol instead of artificially low BTC-hedged residual vol."""
    mod = _load_cli_module("scripts/analytics/run_hl_micro_alpha_paper_tick.py", "run_hl_ma_pr2_unhedged")
    # Strongly BTC-correlated coin (beta=1.0, huge BTC swings +/-2%/h, tiny residual +/-0.1%/h)
    btc_rets = {i: (0.02 if i % 2 == 0 else -0.02) for i in range(48)}
    orth_sign = {i: (1.0 if (i // 2) % 2 == 0 else -1.0) for i in range(48)}
    corr_coin_rets = {i: 1.0 * v + 0.001 * orth_sign[i] for i, v in btc_rets.items()}

    _b_h, hedged_rvol = mapaper.compute_beta_and_residual_vol_18m_bps(corr_coin_rets, btc_rets, hedged=True)
    _b_u, unhedged_vol = mapaper.compute_beta_and_residual_vol_18m_bps(corr_coin_rets, btc_rets, hedged=False)
    assert hedged_rvol is not None and unhedged_vol is not None
    # Hedged residual vol is tiny (~5.5 bps), while actual unhedged exposure vol is ~110 bps!
    assert hedged_rvol < 15.0
    assert unhedged_vol > 90.0

    # Verify CLI --no-beta-hedge wires hedged=False into _fetch_live_betas
    captured_hedged: list[bool] = []
    monkeypatch.setattr(mod, "_load_dotenv", lambda _p: None)
    patch_micro_alpha(monkeypatch, "_fetch_live_hl_marks_and_funding", lambda: ({}, {}), cli=mod)
    patch_micro_alpha(monkeypatch, "_fetch_live_hl_market_context", lambda: ({}, {}, {}, {}), cli=mod)
    patch_micro_alpha(monkeypatch, "_fetch_settled_funding_bps_for_open_positions", lambda *_a, **_kw: {}, cli=mod)
    patch_micro_alpha(monkeypatch, "_extract_snapshot_coins", lambda *_a, **_kw: ["ETH"], cli=mod)

    def _fake_candle_returns(_client, coin, _start, _end):
        return {"BTC": btc_rets, "ETH": corr_coin_rets}.get(coin, {})

    patch_micro_alpha(monkeypatch, "_fetch_candle_returns", _fake_candle_returns, cli=mod)
    orig_fetch_betas = mod._fetch_live_betas

    def _spy_fetch_betas(*args, **kwargs):
        captured_hedged.append(bool(kwargs.get("hedged", True)))
        return orig_fetch_betas(*args, **kwargs)

    patch_micro_alpha(monkeypatch, "_fetch_live_betas", _spy_fetch_betas, cli=mod)
    captured_tick: dict[str, Any] = {}

    def _fake_tick(**kwargs):
        captured_tick.update(kwargs)
        return {"status": "duplicate_hour_skipped", "tick": {"ts_ms": 1}}

    patch_micro_alpha(monkeypatch, "run_micro_alpha_paper_tick", _fake_tick)
    res = CliRunner().invoke(mod.app, ["--state-dir", str(tmp_path / "ma_unhedged"), "--no-beta-hedge"])
    assert res.exit_code == 0, res.output
    assert captured_hedged == [False]
    assert captured_tick["live_residual_vol_18m_bps"]["ETH"] == pytest.approx(unhedged_vol, abs=0.1)


def test_micro_alpha_extract_snapshot_coins_uses_shared_fallback_candidates(tmp_path: Path) -> None:
    """Codex P2: standalone CLI without --snapshot-path discovers coins from hl_liq_funding_alpha/snapshot.json."""
    import json

    mod = _load_cli_module("scripts/analytics/run_hl_micro_alpha_paper_tick.py", "run_hl_ma_pr2_snap_fallback")
    state_dir = tmp_path / "hl_micro_alpha_paper"
    alpha_dir = tmp_path / "hl_liq_funding_alpha"
    alpha_dir.mkdir(parents=True)
    (alpha_dir / "snapshot.json").write_text(
        json.dumps(
            {
                "observed_at_ms": _ts_utc(2026, 12, 3, 12, 55, 0),
                "clusters": [],
                "funding_micro": [{"coin": "XMR"}, {"coin": "ETH"}],
            }
        ),
        encoding="utf-8",
    )
    assert mod._extract_snapshot_coins(state_dir, None) == ["ETH", "XMR"]


def test_micro_alpha_fetch_live_betas_keeps_beta_and_rvol_atomically_paired_on_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Codex P2: per-coin candle failure preserves earlier (beta, rvol) pairs; outer failure leaves out_residual_vol empty."""
    mod = _load_cli_module("scripts/analytics/run_hl_micro_alpha_paper_tick.py", "run_hl_ma_pr2_atomic_pair")
    btc_rets = {i: (0.01 if i % 2 == 0 else -0.01) for i in range(48)}
    orth_sign = {i: (1.0 if (i // 2) % 2 == 0 else -1.0) for i in range(48)}
    xmr_rets = {i: 2.0 * v + 0.002 * orth_sign[i] for i, v in btc_rets.items()}

    # 1. Per-coin failure on FLAKY must preserve XMR's fitted (beta=2.0, rvol) pair atomically
    def _flaky_coin(_client, coin, _start, _end):
        if coin == "BTC":
            return btc_rets
        if coin == "XMR":
            return xmr_rets
        raise RuntimeError("transient timeout")

    patch_micro_alpha(monkeypatch, "_fetch_candle_returns", _flaky_coin, cli=mod)
    rvols_partial: dict[str, float] = {}
    betas_partial = mod._fetch_live_betas(
        ["XMR", "FLAKY"],
        now_ms=_ts_utc(2026, 12, 3, 12, 56, 30),
        out_residual_vol_18m_bps=rvols_partial,
    )
    assert "XMR" in betas_partial and betas_partial["XMR"] == pytest.approx(2.0, abs=0.05)
    assert set(rvols_partial.keys()) == {"XMR"}
    assert "FLAKY" not in betas_partial and "FLAKY" not in rvols_partial

    # 2. Outer hedge-fetch failure must return {} AND leave out_residual_vol_18m_bps completely empty
    def _hedge_fails(_client, _coin, _start, _end):
        raise RuntimeError("hedge fetch failed")

    patch_micro_alpha(monkeypatch, "_fetch_candle_returns", _hedge_fails, cli=mod)
    rvols_fail: dict[str, float] = {}
    betas_fail = mod._fetch_live_betas(
        ["XMR"],
        now_ms=_ts_utc(2026, 12, 3, 12, 56, 30),
        out_residual_vol_18m_bps=rvols_fail,
    )
    assert betas_fail == {}
    assert rvols_fail == {}
