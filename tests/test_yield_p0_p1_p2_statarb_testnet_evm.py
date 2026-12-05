"""Comprehensive Milestone M4 tests for F4 (stat_arb), F12 (Stat-Arb ALO/SL/TP/vol-sizing), F13 (Testnet Executor), and F18 (HyperEVM RPC)."""

from __future__ import annotations

import ast
import importlib.util
import inspect
import json
from pathlib import Path
import time
from typing import Any

import httpx
import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from hl_quant import hl_hyperevm_defi as evm
from hl_quant import hl_stat_arb_paper as sa
from hl_quant import hl_testnet_executor as ex
from hl_quant import hl_testnet_risk as risk


def _load_script(rel_path: str, mod_name: str):
    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location(mod_name, root / rel_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _mean_reverting_pair(
    *,
    n: int = 60,
    last_spread: float = -0.04,
    noise_sd: float = 0.004,
    seed: int = 123,
) -> tuple[list[float], list[float]]:
    rng = np.random.default_rng(seed)
    sb = [100.0] * n
    spread = np.zeros(n)
    for i in range(1, n):
        spread[i] = 0.55 * spread[i - 1] + rng.normal(0.0, noise_sd)
    spread[-1] = last_spread
    sa_px = (100.0 * np.exp(spread)).tolist()
    return sa_px, sb


# --------------------------------------------------------------------------- F4 (stat_arb_paper)


def test_stat_arb_0pos_auto_sweeps_to_treasury_and_pulls_back_on_signal(tmp_path: Path) -> None:
    t0 = 1_796_000_000_000
    sa_dir = tmp_path / "sa_sweep"
    calm_a = [100.0 + (0.2 if i % 2 == 0 else -0.2) for i in range(60)]
    calm_b = [100.0 for _ in range(60)]

    cfg = sa.StatArbPaperConfig(
        starting_capital_usd=100_000.0,
        enable_treasury_auto_sweep=True,
        treasury_margin_buffer_share=0.10,
        idle_cash_lending_apr_pct=5.5,
        slot_notional_usd=10_000.0,
    )

    # Tick 1: 0 positions -> 0% free_cash retained, 100% swept into centralized Treasury pool
    r1 = sa.run_stat_arb_paper_tick(
        state_dir=sa_dir,
        cfg=cfg,
        now_ms=t0,
        pairs=(("HYPE", "SOL"),),
        candle_closes={"HYPE": calm_a, "SOL": calm_b},
        live_marks={"HYPE": calm_a[-1], "SOL": calm_b[-1]},
    )
    st1 = r1["state"]
    assert len(st1["positions"]) == 0
    assert st1["free_cash_usd"] == pytest.approx(0.0)
    assert st1["swept_treasury_usd"] == pytest.approx(100_000.0)
    assert st1["in_centralized_treasury"] is True
    assert st1["capital_pullback_on_signal"] is False
    assert st1["free_cash_usd"] + st1["swept_treasury_usd"] == pytest.approx(st1["equity_usd"], abs=0.02)

    # Tick 2 (+24h): still 0 positions -> accrues Tier-0 lending yield at 5.5% APR
    r2 = sa.run_stat_arb_paper_tick(
        state_dir=sa_dir,
        cfg=cfg,
        now_ms=t0 + 24 * 3_600_000,
        pairs=(("HYPE", "SOL"),),
        candle_closes={"HYPE": calm_a, "SOL": calm_b},
        live_marks={"HYPE": calm_a[-1], "SOL": calm_b[-1]},
    )
    st2 = r2["state"]
    assert st2["cum_idle_yield_usd"] > 10.0
    assert st2["equity_usd"] > 100_000.0
    assert st2["free_cash_usd"] == pytest.approx(0.0)
    assert st2["in_centralized_treasury"] is True
    assert st2["swept_treasury_usd"] == pytest.approx(st2["equity_usd"], abs=0.02)

    # Tick 3 (+48h): actionable signal arrives -> pulls back swept cash to fund entry, leaves <= 10% buffer
    sig_a, sig_b = _mean_reverting_pair(last_spread=-0.035, noise_sd=0.005)
    r3 = sa.run_stat_arb_paper_tick(
        state_dir=sa_dir,
        cfg=cfg,
        now_ms=t0 + 48 * 3_600_000,
        pairs=(("HYPE", "SOL"),),
        candle_closes={"HYPE": sig_a, "SOL": sig_b},
        live_marks={"HYPE": sig_a[-1], "SOL": sig_b[-1]},
    )
    st3 = r3["state"]
    assert "HYPE/SOL" in st3["positions"]
    assert st3["in_centralized_treasury"] is False
    assert st3["capital_pullback_on_signal"] is True
    assert st3["capital_pulled_back_usd"] > 0.0
    assert st3["free_cash_usd"] <= 0.10 * st3["equity_usd"] + 0.02
    locked = sum(p["margin_locked_usd"] for p in st3["positions"].values())
    assert st3["free_cash_usd"] + st3["swept_treasury_usd"] + locked == pytest.approx(st3["equity_usd"], abs=0.02)

    ticks_df = pd.read_parquet(sa_dir / "ticks.parquet")
    assert "swept_treasury_usd" in ticks_df.columns
    assert "tick_idle_yield_usd" in ticks_df.columns


def test_stat_arb_cli_exposes_f4_and_f12_defaults() -> None:
    sa_cli = _load_script("scripts/analytics/run_hl_stat_arb_paper_tick.py", "run_hl_stat_arb_paper_tick_m4")
    sig = inspect.signature(sa_cli.main)
    assert sig.parameters["stop_z"].default.default == 3.1
    assert sig.parameters["exit_z"].default.default == 0.10
    assert sig.parameters["use_alo_maker"].default.default is True
    assert sig.parameters["maker_fee_bps"].default.default == 1.5
    assert sig.parameters["enable_cointegration_break_exit"].default.default is True
    assert sig.parameters["enable_vol_jump_exit"].default.default is True
    assert sig.parameters["enable_vol_scaled_sizing"].default.default is True
    assert sig.parameters["min_tp_cost_mult"].default.default == 2.0
    assert sig.parameters["idle_cash_lending_apr_pct"].default.default is None
    assert sig.parameters["treasury_margin_buffer_share"].default.default == 0.10


# --------------------------------------------------------------------------- F12 (stat_arb_paper)


def test_stat_arb_alo_maker_l2_fallback_and_locked_book_post_only_guard(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from hl_quant import hl_mm_avellaneda_stoikov as mm

    t0 = 1_796_000_000_000
    sa_a, sa_b = _mean_reverting_pair(last_spread=-0.035, noise_sd=0.005)
    px_a = sa_a[-1]
    px_b = sa_b[-1]

    # 1. With explicit L2 books -> post-only ALO limits strictly inside/on passive side, used_l2_fallback=False
    books = {
        "HYPE": ([(px_a * 0.999, 50.0)], [(px_a * 1.001, 50.0)]),
        "SOL": ([(px_b * 0.999, 50.0)], [(px_b * 1.001, 50.0)]),
    }
    cfg = sa.StatArbPaperConfig(use_alo_maker=True, maker_fee_bps=1.5, min_alo_cost_bps=0.5)
    r_l2 = sa.run_stat_arb_paper_tick(
        state_dir=tmp_path / "sa_l2",
        cfg=cfg,
        now_ms=t0,
        pairs=(("HYPE", "SOL"),),
        candle_closes={"HYPE": sa_a, "SOL": sa_b},
        live_marks={"HYPE": px_a, "SOL": px_b},
        l2_books=books,
    )
    pos_l2 = r_l2["state"]["positions"]["HYPE/SOL"]
    assert pos_l2["execution_mode"] == "ALO"
    assert pos_l2["tif"] == "Alo"
    assert pos_l2["used_l2_fallback"] is False
    assert pos_l2["entry_limit_px_a"] < px_a * 1.001  # Long HYPE buy limit < best_ask
    assert pos_l2["entry_limit_px_b"] > px_b * 0.999  # Short SOL sell limit > best_bid

    # 2. Without L2 books -> mid_px fallback marks used_l2_fallback=True and charges maker_fee_bps
    r_fb = sa.run_stat_arb_paper_tick(
        state_dir=tmp_path / "sa_fb",
        cfg=cfg,
        now_ms=t0,
        pairs=(("HYPE", "SOL"),),
        candle_closes={"HYPE": sa_a, "SOL": sa_b},
        live_marks={"HYPE": px_a, "SOL": px_b},
    )
    pos_fb = r_fb["state"]["positions"]["HYPE/SOL"]
    assert pos_fb["used_l2_fallback"] is True
    assert pos_fb["cum_cost_usd"] == pytest.approx(
        (pos_fb["notional_a_usd"] + pos_fb["notional_b_usd"]) * 1.5 / 1e4, rel=1e-4
    )

    # 3. One-tick floor (post_only_safe=False) rejects entry with alo_post_only_unsafe
    orig_quote_fn = mm.compute_passive_execution_quote

    def _unsafe_buy(*args, **kwargs):
        q = orig_quote_fn(*args, **kwargs)
        if q.side == "buy":
            return mm.PassiveLegExecutionQuote(
                **{**q.to_dict(), "post_only_safe": False, "halt_reason": "one_tick_floor_no_post_only_buy"}
            )
        return q

    monkeypatch.setattr(mm, "compute_passive_execution_quote", _unsafe_buy)
    r_lock = sa.run_stat_arb_paper_tick(
        state_dir=tmp_path / "sa_lock",
        cfg=cfg,
        now_ms=t0,
        pairs=(("HYPE", "SOL"),),
        candle_closes={"HYPE": sa_a, "SOL": sa_b},
        live_marks={"HYPE": px_a, "SOL": px_b},
        l2_books=books,
    )
    assert r_lock["state"]["positions"] == {}
    assert sum(r_lock["state"]["gate_rejections"].values()) >= 1
    assert any(
        "one_tick_floor" in str(ev.get("detail", ""))
        for ev in (r_lock["state"].get("recent_gate_rejections") or [])
    )

    # 4. Voluntary TP exit deferred when exit ALO quote is post_only_safe=False, while stop_z protective exit still executes
    tp_dir = tmp_path / "sa_defer"
    monkeypatch.setattr(mm, "compute_passive_execution_quote", orig_quote_fn)
    sa.run_stat_arb_paper_tick(
        state_dir=tp_dir,
        cfg=sa.StatArbPaperConfig(use_alo_maker=True, stop_z=3.1, enable_cointegration_break_exit=False, enable_vol_jump_exit=False),
        now_ms=t0,
        pairs=(("HYPE", "SOL"),),
        candle_closes={"HYPE": sa_a, "SOL": sa_b},
        live_marks={"HYPE": px_a, "SOL": px_b},
        l2_books=books,
    )
    assert "HYPE/SOL" in json.loads((tp_dir / "state.json").read_text())["positions"]

    def _unsafe_sell(*args, **kwargs):
        q = orig_quote_fn(*args, **kwargs)
        if q.side == "sell":
            return mm.PassiveLegExecutionQuote(
                **{**q.to_dict(), "post_only_safe": False, "halt_reason": "one_tick_floor_no_post_only_sell"}
            )
        return q

    monkeypatch.setattr(mm, "compute_passive_execution_quote", _unsafe_sell)
    mu_h = float(np.mean(np.log(np.asarray(sa_a[:-1])) - np.log(np.asarray(sa_b[:-1]))))
    sd_h = float(np.std(np.log(np.asarray(sa_a[:-1])) - np.log(np.asarray(sa_b[:-1])), ddof=1))
    px_cross = float(100.0 * np.exp(mu_h + 0.05 * sd_h))
    r_defer = sa.run_stat_arb_paper_tick(
        state_dir=tp_dir,
        cfg=sa.StatArbPaperConfig(use_alo_maker=True, stop_z=3.1, enable_cointegration_break_exit=False, enable_vol_jump_exit=False),
        now_ms=t0 + 3_600_000,
        pairs=(("HYPE", "SOL"),),
        candle_closes={"HYPE": sa_a[:-1] + [px_cross], "SOL": sa_b},
        live_marks={"HYPE": px_cross, "SOL": px_b},
        l2_books=books,
    )
    assert "HYPE/SOL" in r_defer["state"]["positions"]

    px_stop = float(100.0 * np.exp(mu_h - 3.3 * sd_h))
    r_prot = sa.run_stat_arb_paper_tick(
        state_dir=tp_dir,
        cfg=sa.StatArbPaperConfig(use_alo_maker=True, stop_z=3.1, enable_cointegration_break_exit=False, enable_vol_jump_exit=False),
        now_ms=t0 + 2 * 3_600_000,
        pairs=(("HYPE", "SOL"),),
        candle_closes={"HYPE": sa_a[:-1] + [px_stop], "SOL": sa_b},
        live_marks={"HYPE": px_stop, "SOL": px_b},
        l2_books=books,
    )
    assert r_prot["state"]["positions"] == {}
    assert r_prot["trades_this_tick"][0]["reason"].startswith("stop_z(")


def test_stat_arb_tightened_stop_z_cointegration_break_and_vol_jump_exits(tmp_path: Path) -> None:
    t0 = 1_796_000_000_000
    sa_a, sa_b = _mean_reverting_pair(last_spread=-0.035, noise_sd=0.005)

    # 1. Tightened stop_z=3.1 triggers at z=-3.25 (below legacy 3.5)
    cfg = sa.StatArbPaperConfig(stop_z=3.1, enable_cointegration_break_exit=False, enable_vol_jump_exit=False)
    sa_dir1 = tmp_path / "sa_stop"
    sa.run_stat_arb_paper_tick(
        state_dir=sa_dir1,
        cfg=cfg,
        now_ms=t0,
        pairs=(("HYPE", "SOL"),),
        candle_closes={"HYPE": sa_a, "SOL": sa_b},
        live_marks={"HYPE": sa_a[-1], "SOL": sa_b[-1]},
    )
    # Construct z ~ -3.25 (within [-3.5, -3.1])
    sd_hist = float(np.std(np.log(np.asarray(sa_a[:-1])) - np.log(np.asarray(sa_b[:-1])), ddof=1))
    mu_hist = float(np.mean(np.log(np.asarray(sa_a[:-1])) - np.log(np.asarray(sa_b[:-1]))))
    px_stop = 100.0 * np.exp(mu_hist - 3.25 * sd_hist)
    r_stop = sa.run_stat_arb_paper_tick(
        state_dir=sa_dir1,
        cfg=cfg,
        now_ms=t0 + 3_600_000,
        pairs=(("HYPE", "SOL"),),
        candle_closes={"HYPE": sa_a[:-1] + [px_stop], "SOL": sa_b},
        live_marks={"HYPE": px_stop, "SOL": sa_b[-1]},
    )
    assert r_stop["state"]["positions"] == {}
    assert r_stop["trades_this_tick"][0]["reason"].startswith("stop_z(")

    # 2. Cointegration-break exit when ADF > -2.0 and Hurst > 0.55 and trending (|z| < stop_z)
    sa_dir2 = tmp_path / "sa_coint"
    cfg_coint = sa.StatArbPaperConfig(
        stop_z=5.0,
        enable_cointegration_break_exit=True,
        exit_max_adf_tstat=-2.0,
        exit_max_hurst=0.55,
        enable_vol_jump_exit=False,
    )
    sa.run_stat_arb_paper_tick(
        state_dir=sa_dir2,
        cfg=cfg_coint,
        now_ms=t0,
        pairs=(("HYPE", "SOL"),),
        candle_closes={"HYPE": sa_a, "SOL": sa_b},
        live_marks={"HYPE": sa_a[-1], "SOL": sa_b[-1]},
    )
    # Replace series with downward trending random walk (high Hurst > 0.55, ADF > -2.0, z in (-stop_z, -exit_z))
    rng_rw = np.random.default_rng(0)
    trend_spread = np.cumsum(rng_rw.normal(-0.004, 0.002, 60))
    trend_a = (100.0 * np.exp(trend_spread)).tolist()
    trend_b = [100.0] * 60
    r_coint = sa.run_stat_arb_paper_tick(
        state_dir=sa_dir2,
        cfg=cfg_coint,
        now_ms=t0 + 3_600_000,
        pairs=(("HYPE", "SOL"),),
        candle_closes={"HYPE": trend_a, "SOL": trend_b},
        live_marks={"HYPE": trend_a[-1], "SOL": trend_b[-1]},
    )
    assert r_coint["state"]["positions"] == {}
    assert r_coint["trades_this_tick"][0]["reason"].startswith("cointegration_break(")

    # 3. Volatility-jump exit when recent 6-bar diff vol jumps >= 2.5x baseline while |z| < stop_z
    sa_dir3 = tmp_path / "sa_vjump"
    cfg_vj = sa.StatArbPaperConfig(
        stop_z=5.0,
        enable_cointegration_break_exit=False,
        enable_vol_jump_exit=True,
        vol_jump_short_window=6,
        vol_jump_exit_mult=2.5,
    )
    sa.run_stat_arb_paper_tick(
        state_dir=sa_dir3,
        cfg=cfg_vj,
        now_ms=t0,
        pairs=(("HYPE", "SOL"),),
        candle_closes={"HYPE": sa_a, "SOL": sa_b},
        live_marks={"HYPE": sa_a[-1], "SOL": sa_b[-1]},
    )
    vj_spread = np.array([0.002 if i % 2 == 0 else -0.002 for i in range(60)], dtype=float)
    vj_spread[-6:] = [-0.025, 0.025, -0.025, 0.025, -0.025, -0.015]
    vj_a = (100.0 * np.exp(vj_spread)).tolist()
    r_vj = sa.run_stat_arb_paper_tick(
        state_dir=sa_dir3,
        cfg=cfg_vj,
        now_ms=t0 + 3_600_000,
        pairs=(("HYPE", "SOL"),),
        candle_closes={"HYPE": vj_a, "SOL": sa_b},
        live_marks={"HYPE": vj_a[-1], "SOL": sa_b[-1]},
    )
    assert r_vj["state"]["positions"] == {}
    assert r_vj["trades_this_tick"][0]["reason"].startswith("vol_jump_stop(")


def test_stat_arb_vol_scaled_sizing_and_tp_2x_cost_gate(tmp_path: Path) -> None:
    cfg = sa.StatArbPaperConfig(
        enable_vol_scaled_sizing=True,
        target_spread_vol=0.015,
        min_vol_scale=0.35,
        max_vol_scale=1.0,
    )
    assert sa.compute_vol_scaled_slot_scale(0.030, cfg) == pytest.approx(0.50)
    assert sa.compute_vol_scaled_slot_scale(0.100, cfg) == pytest.approx(0.35)
    assert sa.compute_vol_scaled_slot_scale(0.005, cfg) == pytest.approx(1.00)

    # Entry hurdle: tight std_log_ratio=0.0002 with z=-2.2 -> exp_gross_bps = 2.1 * 2 = 4.2 bps <= 2 * 3.0 = 6.0 bps -> rejected!
    t0 = 1_796_000_000_000
    tight_a, tight_b = _mean_reverting_pair(last_spread=-0.0005, noise_sd=0.00015)
    r_hurdle = sa.run_stat_arb_paper_tick(
        state_dir=tmp_path / "sa_hurdle",
        cfg=cfg,
        now_ms=t0,
        pairs=(("HYPE", "SOL"),),
        candle_closes={"HYPE": tight_a, "SOL": tight_b},
        live_marks={"HYPE": tight_a[-1], "SOL": tight_b[-1]},
    )
    assert r_hurdle["state"]["positions"] == {}
    assert r_hurdle["state"]["gate_rejections"].get("roe_hurdle", 0) >= 1

    # TP band gate: open a position, then move z into [-0.10, 0) while gross_pnl <= 2 * est_rt_cost -> hold!
    sa_dir = tmp_path / "sa_tp"
    wide_a, wide_b = _mean_reverting_pair(last_spread=-0.08, noise_sd=0.020)
    cfg_tp = sa.StatArbPaperConfig(
        exit_z=0.10,
        min_tp_cost_mult=2.0,
        enable_cointegration_break_exit=False,
        enable_vol_jump_exit=False,
        slot_notional_usd=10_000.0,
    )
    r_open = sa.run_stat_arb_paper_tick(
        state_dir=sa_dir,
        cfg=cfg_tp,
        now_ms=t0,
        pairs=(("HYPE", "SOL"),),
        candle_closes={"HYPE": wide_a, "SOL": wide_b},
        live_marks={"HYPE": wide_a[-1], "SOL": wide_b[-1]},
    )
    pos = r_open["state"]["positions"]["HYPE/SOL"]
    assert pos["vol_scale"] < 1.0  # high-vol spread was scaled down

    # Force last_px_a close to target mark so MTM gross_pnl is tiny (~$1 < 2 * ~$6 rt_cost) while z = -0.05 in [-0.10, 0)
    mu_h = float(np.mean(np.log(np.asarray(wide_a[:-1])) - np.log(np.asarray(wide_b[:-1]))))
    sd_h = float(np.std(np.log(np.asarray(wide_a[:-1])) - np.log(np.asarray(wide_b[:-1])), ddof=1))
    px_band = float(100.0 * np.exp(mu_h - 0.05 * sd_h))
    st = json.loads((sa_dir / "state.json").read_text(encoding="utf-8"))
    st["positions"]["HYPE/SOL"]["last_px_a"] = px_band * 0.9999
    (sa_dir / "state.json").write_text(json.dumps(st), encoding="utf-8")

    r_hold = sa.run_stat_arb_paper_tick(
        state_dir=sa_dir,
        cfg=cfg_tp,
        now_ms=t0 + 3_600_000,
        pairs=(("HYPE", "SOL"),),
        candle_closes={"HYPE": wide_a[:-1] + [px_band], "SOL": wide_b},
        live_marks={"HYPE": px_band, "SOL": wide_b[-1]},
    )
    assert "HYPE/SOL" in r_hold["state"]["positions"]

    # Now cross zero (z = +0.05) -> closes cleanly as mean_reverted
    px_cross = float(100.0 * np.exp(mu_h + 0.05 * sd_h))
    r_close = sa.run_stat_arb_paper_tick(
        state_dir=sa_dir,
        cfg=cfg_tp,
        now_ms=t0 + 2 * 3_600_000,
        pairs=(("HYPE", "SOL"),),
        candle_closes={"HYPE": wide_a[:-1] + [px_cross], "SOL": wide_b},
        live_marks={"HYPE": px_cross, "SOL": wide_b[-1]},
    )
    assert "HYPE/SOL" not in r_close["state"]["positions"]
    assert r_close["trades_this_tick"][0]["reason"].startswith("mean_reverted(")


# --------------------------------------------------------------------------- F13 (testnet_executor)


def test_testnet_no_circular_import_and_security_invariants() -> None:
    root = Path(__file__).resolve().parents[1]
    exec_src = (root / "src/hl_quant/hl_testnet_executor.py").read_text(encoding="utf-8")
    tree = ast.parse(exec_src)
    top_level_imports = []
    for node in tree.body:
        if isinstance(node, ast.Import):
            top_level_imports.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            top_level_imports.append(node.module or "")
    assert not any("hl_mm_avellaneda_stoikov" in m for m in top_level_imports)
    assert ex.TESTNET_API_URL == "https://api.hyperliquid-testnet.xyz"
    assert "api.hyperliquid.xyz" not in exec_src

    cli_mod = _load_script("scripts/analytics/run_hl_testnet_executor.py", "run_hl_testnet_executor_sec")
    cli_sig = inspect.signature(cli_mod.main)
    assert cli_sig.parameters["execute_testnet"].default.default is False


def test_testnet_cli_spot_perp_paper_fallback_and_no_sign_inversion(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    cli_mod = _load_script("scripts/analytics/run_hl_testnet_executor.py", "run_hl_testnet_executor_sp")
    sp_dir = tmp_path / "paper" / "hl_spot_perp_paper"
    sp_dir.mkdir(parents=True)
    (sp_dir / "state.json").write_text(
        json.dumps(
            {
                "equity_usd": 100_000.0,
                "positions": {
                    "ETH": {"base_symbol": "ETH", "direction": "forward", "perp_notional_usd": 15_000.0},
                    "SOL": {"base_symbol": "SOL", "direction": "forward", "perp_notional_usd": 5_000.0},
                },
            }
        ),
        encoding="utf-8",
    )

    monkeypatch.setenv("HL_DATA_ROOT", str(tmp_path / "paper"))
    monkeypatch.delenv("HL_TESTNET_SIGNAL_SOURCE", raising=False)
    monkeypatch.delenv("HL_TESTNET_ALLOW_COINS", raising=False)
    monkeypatch.delenv("HL_TESTNET_ACCOUNT_ADDRESS", raising=False)
    monkeypatch.delenv("HL_TESTNET_PRIVATE_KEY", raising=False)
    monkeypatch.setattr(cli_mod, "_load_dotenv", lambda _p: None)
    monkeypatch.setattr(
        ex,
        "fetch_testnet_meta",
        lambda _c: {
            "ETH": ex.AssetSpec("ETH", sz_decimals=4, max_leverage=25),
            "SOL": ex.AssetSpec("SOL", sz_decimals=2, max_leverage=20),
            "SUI": ex.AssetSpec("SUI", sz_decimals=1, max_leverage=10),
        },
    )
    monkeypatch.setattr(
        ex,
        "fetch_testnet_book_tops_and_depth",
        lambda _c, coins, open_orders=None: (
            {c: (100.0, 100.05, 1_796_000_000_000) for c in coins},
            {c: (50_000.0, 50_000.0) for c in coins},
        ),
    )
    monkeypatch.setattr(
        cli_mod.risk,
        "fetch_testnet_asset_ctxs",
        lambda _c: {
            c: risk.AssetCtx(100.0, 100.0, 10.0, 1.0, 100_000_000.0, 30_000_000.0)
            for c in ("ETH", "SOL", "SUI")
        },
    )
    monkeypatch.setattr(ex, "fetch_testnet_funding_apr", lambda _c: {})

    captured: dict[str, Any] = {}

    def _fake_exec(account, valid_targets, meta, bbo, adapter, *, limits, **kwargs):
        captured["valid_targets"] = dict(valid_targets)
        captured["limits"] = limits
        return {"status": "ok", "placed_count": 0, "orders": []}

    monkeypatch.setattr(ex, "execute_rebalance_cycle", _fake_exec)

    runner = CliRunner()
    res = runner.invoke(
        cli_mod.app,
        [
            "--neutralize-net",
            "--hwm-state",
            str(tmp_path / "hwm.json"),
            "--mm-audit-log",
            str(tmp_path / "mm.jsonl"),
            "--onchain-events-json",
            str(tmp_path / "onchain.json"),
        ],
    )
    assert res.exit_code == 0, res.output
    # Both spot_perp forward hedge legs MUST remain negative (SOL must NOT be flipped to +0.05!)
    assert captured["valid_targets"]["ETH"] == pytest.approx(-0.15)
    assert captured["valid_targets"]["SOL"] == pytest.approx(-0.05)

    # Composite spot_perp+stat_arb preserves spot_perp net hedge offset (-0.20) while balancing stat_arb (+0.05/-0.05)
    sa_dir = tmp_path / "paper" / "hl_stat_arb_paper"
    sa_dir.mkdir(parents=True)
    (sa_dir / "state.json").write_text(
        json.dumps(
            {
                "equity_usd": 100_000.0,
                "positions": {
                    "SUI/SOL": {
                        "coin_a": "SUI",
                        "coin_b": "SOL",
                        "sign_a": 1.0,
                        "notional_a_usd": 5_000.0,
                        "notional_b_usd": 5_000.0,
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    res_comp = runner.invoke(
        cli_mod.app,
        [
            "--signal-source",
            "spot_perp+stat_arb",
            "--neutralize-net",
            "--hwm-state",
            str(tmp_path / "hwm.json"),
            "--mm-audit-log",
            str(tmp_path / "mm.jsonl"),
            "--onchain-events-json",
            str(tmp_path / "onchain.json"),
        ],
    )
    assert res_comp.exit_code == 0, res_comp.output
    assert captured["valid_targets"]["ETH"] == pytest.approx(-0.15)
    assert captured["valid_targets"]["SOL"] == pytest.approx(-0.10)
    assert captured["valid_targets"]["SUI"] == pytest.approx(0.05)


def test_testnet_per_coin_1_5pct_sl_cooldown_and_exec10_exemption(tmp_path: Path) -> None:
    assert ex.RiskLimits().max_coin_unrealized_loss_pct_equity == 1.5
    cli_mod = _load_script("scripts/analytics/run_hl_testnet_executor.py", "run_hl_testnet_executor_sl")
    assert inspect.signature(cli_mod.main).parameters["max_coin_unrealized_loss_pct_equity"] is not None

    now = 1_796_000_000_000
    meta = {
        "ETH": ex.AssetSpec("ETH", sz_decimals=4, max_leverage=25),
        "BTC": ex.AssetSpec("BTC", sz_decimals=5, max_leverage=40),
        "SOL": ex.AssetSpec("SOL", sz_decimals=2, max_leverage=20),
    }
    bbo = {
        "ETH": (1999.8, 2000.2, now),
        "BTC": (99_990.0, 100_010.0, now),
        "SOL": (100.0, 100.02, now),
    }
    cd_path = tmp_path / "sl_cooldowns.json"

    # ETH has exact -1.5% NAV unrealized loss (-$150 on $10,000), while SOL replacement leg is blocked by thin/extra
    # so EXEC-10 runs — ETH's mandatory stop-loss reduce_only sell MUST NOT be trimmed by EXEC-10!
    acct = ex.AccountSnapshot(
        equity_usd=10_000.0,
        free_margin_usd=8_000.0,
        positions_sz={"ETH": 1.0, "BTC": -0.02},
        position_notional_usd={"ETH": 2_000.0, "BTC": -2_000.0},
        position_unrealized_pnl_usd={"ETH": -150.0, "BTC": 10.0},
        position_leverage={"ETH": ("cross", 3), "BTC": ("cross", 3), "SOL": ("cross", 3)},
        open_orders=[],
        observed_at_ms=now,
    )
    limits = ex.RiskLimits(
        max_coin_unrealized_loss_pct_equity=1.5,
        coin_stop_loss_cooldown_hours=24.0,
        max_post_trade_net_delta_pct=3.0,
        min_entry_top5_depth_usd=0.0,
    )
    res1 = ex.execute_rebalance_cycle(
        acct,
        {"ETH": 0.20, "BTC": -0.20, "SOL": 0.20},
        meta,
        bbo,
        ex.DryRunAdapter(),
        limits=limits,
        now_ms=now,
        blocked_entry_coins={"SOL"},
        stop_loss_cooldowns_path=cd_path,
    )
    assert res1["coin_stop_loss_triggered"] == ["ETH"]
    assert res1["coin_stop_loss_cooldown_coins"] == ["ETH"]
    eth_close_orders = [o for o in res1["orders"] if o["coin"] == "ETH"]
    assert len(eth_close_orders) == 2
    assert all(o["reduce_only"] is True and o["side"] == "sell" for o in eth_close_orders)
    assert sum(o["sz"] for o in eth_close_orders) == pytest.approx(1.0)
    assert cd_path.is_file()

    # Cycle 2 (+1h): ETH is now flat, signal still asks for ETH=+0.20 -> cooldown MUST block re-entry
    acct_flat = ex.AccountSnapshot(
        equity_usd=10_000.0,
        free_margin_usd=10_000.0,
        positions_sz={},
        position_leverage={"ETH": ("cross", 3), "BTC": ("cross", 3)},
        open_orders=[],
        observed_at_ms=now + 3_600_000,
    )
    bbo2 = {
        "ETH": (1999.8, 2000.2, now + 3_600_000),
        "BTC": (99_990.0, 100_010.0, now + 3_600_000),
    }
    res2 = ex.execute_rebalance_cycle(
        acct_flat,
        {"ETH": 0.20, "BTC": -0.20},
        meta,
        bbo2,
        ex.DryRunAdapter(),
        limits=limits,
        now_ms=now + 3_600_000,
        stop_loss_cooldowns_path=cd_path,
    )
    assert res2["coin_stop_loss_cooldown_coins"] == ["ETH"]
    assert not any(o["coin"] == "ETH" for o in res2["orders"])

    # Cycle 3 (+25h): cooldown expired -> ETH entry allowed again
    t3 = now + 25 * 3_600_000
    acct_flat3 = ex.AccountSnapshot(
        equity_usd=10_000.0,
        free_margin_usd=10_000.0,
        positions_sz={},
        position_leverage={"ETH": ("cross", 3), "BTC": ("cross", 3)},
        open_orders=[],
        observed_at_ms=t3,
    )
    bbo3 = {"ETH": (1999.8, 2000.2, t3), "BTC": (99_990.0, 100_010.0, t3)}
    res3 = ex.execute_rebalance_cycle(
        acct_flat3,
        {"ETH": 0.20, "BTC": -0.20},
        meta,
        bbo3,
        ex.DryRunAdapter(),
        limits=limits,
        now_ms=t3,
        stop_loss_cooldowns_path=cd_path,
    )
    assert res3["coin_stop_loss_cooldown_coins"] == []
    assert any(o["coin"] == "ETH" and not o["reduce_only"] for o in res3["orders"])


def test_testnet_liquidity_whitelist_allows_liquid_alts_and_fails_closed_on_thin_or_missing_ctx(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    cli_mod = _load_script("scripts/analytics/run_hl_testnet_executor.py", "run_hl_testnet_executor_wl")
    sa_path = tmp_path / "stat_arb.json"
    sa_path.write_text(
        json.dumps(
            {
                "equity_usd": 100_000.0,
                "positions": {
                    "SUI/AVAX": {
                        "coin_a": "SUI",
                        "coin_b": "AVAX",
                        "sign_a": 1.0,
                        "notional_a_usd": 4_000.0,
                        "notional_b_usd": 4_000.0,
                    },
                    "THIN/WLFI": {
                        "coin_a": "THIN",
                        "coin_b": "WLFI",
                        "sign_a": 1.0,
                        "notional_a_usd": 4_000.0,
                        "notional_b_usd": 4_000.0,
                    },
                },
            }
        ),
        encoding="utf-8",
    )

    monkeypatch.delenv("HL_TESTNET_ALLOW_COINS", raising=False)
    monkeypatch.delenv("HL_TESTNET_BLOCKED_COINS", raising=False)
    monkeypatch.delenv("HL_TESTNET_ACCOUNT_ADDRESS", raising=False)
    monkeypatch.delenv("HL_TESTNET_PRIVATE_KEY", raising=False)
    monkeypatch.setattr(cli_mod, "_load_dotenv", lambda _p: None)
    monkeypatch.setattr(
        ex,
        "fetch_testnet_meta",
        lambda _c: {
            "SUI": ex.AssetSpec("SUI", sz_decimals=1, max_leverage=10),
            "AVAX": ex.AssetSpec("AVAX", sz_decimals=2, max_leverage=10),
            "THIN": ex.AssetSpec("THIN", sz_decimals=1, max_leverage=5),
            "WLFI": ex.AssetSpec("WLFI", sz_decimals=0, max_leverage=5),
        },
    )
    now = 1_796_000_000_000
    monkeypatch.setattr(
        ex,
        "fetch_testnet_book_tops_and_depth",
        lambda _c, coins, open_orders=None: (
            {c: (10.0, 10.005, now) for c in coins},
            {
                "SUI": (50_000.0, 50_000.0),
                "AVAX": (50_000.0, 50_000.0),
                "THIN": (200.0, 200.0),  # < 1,000 top-5 L2 depth
                "WLFI": (50_000.0, 50_000.0),
            },
        ),
    )
    ctxs = {
        "SUI": risk.AssetCtx(10.0, 10.0, 10.0, 1.0, 80_000_000.0, 25_000_000.0),
        "AVAX": risk.AssetCtx(10.0, 10.0, 10.0, 1.0, 90_000_000.0, 30_000_000.0),
        "THIN": risk.AssetCtx(10.0, 10.0, 10.0, 1.0, 5_000_000.0, 1_000_000.0),
        "WLFI": risk.AssetCtx(10.0, 10.0, 10.0, 1.0, 80_000_000.0, 25_000_000.0),
    }
    monkeypatch.setattr(cli_mod.risk, "fetch_testnet_asset_ctxs", lambda _c: ctxs)
    monkeypatch.setattr(ex, "fetch_testnet_funding_apr", lambda _c: {})

    captured: dict[str, Any] = {}
    monkeypatch.setattr(
        ex,
        "execute_rebalance_cycle",
        lambda account, valid_targets, meta, bbo, adapter, **kwargs: captured.update(
            {
                "valid_targets": dict(valid_targets),
                "blocked_entry_coins": set(kwargs.get("blocked_entry_coins") or set()),
            }
        )
        or {"status": "ok", "placed_count": 0, "orders": []},
    )

    runner = CliRunner()
    res = runner.invoke(
        cli_mod.app,
        [
            "--stat-arb-state-json",
            str(sa_path),
            "--signal-source",
            "stat_arb",
            "--hwm-state",
            str(tmp_path / "hwm.json"),
            "--mm-audit-log",
            str(tmp_path / "mm.jsonl"),
            "--onchain-events-json",
            str(tmp_path / "onchain.json"),
        ],
    )
    assert res.exit_code == 0, res.output
    assert {"SUI", "AVAX"} <= set(captured["valid_targets"].keys())
    assert "THIN" in captured["blocked_entry_coins"]
    assert "SUI" not in captured["blocked_entry_coins"]
    assert "AVAX" not in captured["blocked_entry_coins"]

    # Direct fail-closed check: missing ctx in populated asset_ctxs MUST block new entry
    limits = ex.RiskLimits(min_entry_day_vol_usd=50_000_000.0, min_entry_oi_usd=15_000_000.0)
    assert "MISSING" in ex.toxic_asset_blocked_coins(["SUI", "MISSING"], ctxs, limits)


def test_testnet_passive_alo_limit_px_and_locked_book_guard() -> None:
    spec = ex.AssetSpec("ETH", sz_decimals=3, max_leverage=25)
    # Tight spread (<= 3 bps) -> urgency 1.0 joins BBO touch
    px_tight = ex._passive_alo_limit_px("ETH", "buy", 2499.8, 2500.2, spec, notional_usd=500.0)
    assert px_tight == pytest.approx(2499.8)

    # Wider spread (> 3 bps) -> strictly post-only passive ALO
    px_wide_buy = ex._passive_alo_limit_px("ETH", "buy", 2495.0, 2505.0, spec, notional_usd=500.0)
    px_wide_sell = ex._passive_alo_limit_px("ETH", "sell", 2495.0, 2505.0, spec, notional_usd=500.0)
    assert px_wide_buy is not None and px_wide_buy <= 2495.0 and px_wide_buy < 2505.0
    assert px_wide_sell is not None and px_wide_sell >= 2505.0 and px_wide_sell > 2495.0

    # Locked 1-tick floor book cannot safely rest post-only ALO -> returns None
    floor_spec = ex.AssetSpec("TINY", sz_decimals=0, max_leverage=5)
    assert ex._passive_alo_limit_px("TINY", "buy", 0.000001, 0.000001, floor_spec, notional_usd=500.0) is None


# --------------------------------------------------------------------------- F18 (hl_hyperevm_defi)


def test_hyperevm_rpc_url_env_cli_validation_and_defaults(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    assert evm.DEFAULT_MAX_SPOT_ARB_RPC_LATENCY_MS == 100.0
    assert evm.DEFAULT_RPC_PROBE_TIMEOUT_S == 1.5
    assert evm.DEFAULT_RPC_TIMEOUT_S == 5.0

    with pytest.raises(ValueError, match="http"):
        evm._validate_rpc_url("ws://localhost:8545")
    with pytest.raises(ValueError):
        evm._validate_rpc_url("")

    monkeypatch.setenv("HL_HYPEREVM_RPC_URL", "http://127.0.0.1:8545/evm")
    assert evm.default_hyperevm_rpc_url() == "http://127.0.0.1:8545/evm"

    seen_rpc_urls: list[str] = []

    def handler(req: httpx.Request) -> httpx.Response:
        url = str(req.url)
        if url == evm.HYPERCORE_INFO_URL:
            t = json.loads(req.content).get("type")
            if t == "metaAndAssetCtxs":
                return httpx.Response(200, json=[{"universe": []}, []])
            if t == "spotMetaAndAssetCtxs":
                return httpx.Response(200, json=[{"tokens": [], "universe": []}, []])
            return httpx.Response(200, json={})
        if url in (evm.BINANCE_USDCUSDT_BOOK_URL, evm.BYBIT_USDCUSDT_TICKER_URL):
            return httpx.Response(503)  # public CEX USDC/USDT equilibrium (not an RPC call)
        seen_rpc_urls.append(url)
        m = json.loads(req.content)["method"]
        if m == "eth_chainId":
            return httpx.Response(200, json={"jsonrpc": "2.0", "id": 1, "result": "0x3e7"})
        if m == "eth_blockNumber":
            return httpx.Response(200, json={"jsonrpc": "2.0", "id": 1, "result": "0x100"})
        if m == "eth_gasPrice":
            return httpx.Response(200, json={"jsonrpc": "2.0", "id": 1, "result": "0x5f5e100"})
        return httpx.Response(200, json={"jsonrpc": "2.0", "id": 1, "result": "0x0"})

    monkeypatch.delenv("HL_HYPEREVM_RPC_URLS", raising=False)
    monkeypatch.setattr(evm, "DEFAULT_HYPEREVM_POOLS", ())
    monkeypatch.setattr(evm, "fetch_hl_vault_intelligence", lambda _c, info_url="": [])
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        snap_eq = evm.run_hyperevm_defi_scan(client)
    assert seen_rpc_urls and all(u == "http://127.0.0.1:8545/evm" for u in seen_rpc_urls)
    assert snap_eq.chain.usdt0_equilibrium_source == "fallback_constant"

    # CLI --rpc-url flag passes through
    cli_mod = _load_script("scripts/analytics/run_hl_hyperevm_defi_scan.py", "run_hl_hyperevm_defi_scan_m4")
    captured: dict[str, Any] = {}
    monkeypatch.setattr(cli_mod, "_load_dotenv", lambda _p: None)

    def _fake_scan(**kwargs):
        captured.update(kwargs)
        return evm.HyperEVMDefiSnapshot(
            observed_at_ms=1_796_000_000_000,
            chain=evm.HyperEVMChainHealth(999, 100, 0.1, 15.0),
            l1_read_oracles=[],
            evm_arb=[],
            spot_perp_basis=[],
            vaults=[],
            extreme_funding=[],
        )

    monkeypatch.setattr(cli_mod.defi, "run_hyperevm_defi_scan", _fake_scan)
    res = CliRunner().invoke(
        cli_mod.app,
        ["--output-dir", str(tmp_path / "evm"), "--rpc-url", "https://dedicated.local/evm"],
    )
    assert res.exit_code == 0, res.output
    assert captured["rpc_url"] == "https://dedicated.local/evm"


def test_hyperevm_single_call_rtt_and_probe_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    def handler(req: httpx.Request) -> httpx.Response:
        url = str(req.url)
        if url == evm.HYPERCORE_INFO_URL:
            t = json.loads(req.content).get("type")
            if t == "metaAndAssetCtxs":
                return httpx.Response(200, json=[{"universe": []}, []])
            if t == "spotMetaAndAssetCtxs":
                return httpx.Response(200, json=[{"tokens": [], "universe": []}, []])
            return httpx.Response(200, json={})
        m = json.loads(req.content)["method"]
        if m in ("eth_chainId", "eth_gasPrice"):
            time.sleep(0.06)  # 60ms each -> 3-call sum would exceed 100ms, single eth_blockNumber RTT stays < 50ms!
        if m == "eth_chainId":
            return httpx.Response(200, json={"jsonrpc": "2.0", "id": 1, "result": "0x3e7"})
        if m == "eth_blockNumber":
            return httpx.Response(200, json={"jsonrpc": "2.0", "id": 1, "result": "0x100"})
        if m == "eth_gasPrice":
            return httpx.Response(200, json={"jsonrpc": "2.0", "id": 1, "result": "0x5f5e100"})
        return httpx.Response(200, json={"jsonrpc": "2.0", "id": 1, "result": "0x0"})

    monkeypatch.delenv("HL_HYPEREVM_RPC_URLS", raising=False)
    monkeypatch.delenv("HL_HYPEREVM_MAX_ARB_RPC_LATENCY_MS", raising=False)
    monkeypatch.setattr(evm, "DEFAULT_HYPEREVM_POOLS", ())
    monkeypatch.setattr(evm, "fetch_hl_vault_intelligence", lambda _c, info_url="": [])
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        snap = evm.run_hyperevm_defi_scan(client, rpc_url="https://fast.local/evm")
    assert snap.chain.rpc_latency_ms < 50.0
    assert snap.spot_arb_skipped_reason is None

    # Probe timeout propagation & sequential order
    probe_timeouts: list[float | None] = []
    seen_order: list[str] = []

    def fake_rpc_call(client, method, params, *, rpc_url="", timeout=None):
        probe_timeouts.append(timeout)
        seen_order.append(rpc_url)
        if "broken" in rpc_url:
            raise httpx.ReadTimeout("timed out")
        return "0x123"

    monkeypatch.setattr(evm, "rpc_call", fake_rpc_call)
    with httpx.Client() as client:
        best_url, _ = evm.resolve_hyperevm_rpc_url(
            client,
            primary_url="https://primary.rpc/evm",
            candidate_urls="https://broken.rpc/evm,https://fast.rpc/evm",
            probe_timeout_s=1.2,
        )
    assert seen_order == ["https://broken.rpc/evm", "https://fast.rpc/evm", "https://primary.rpc/evm"]
    assert all(t == pytest.approx(1.2) for t in probe_timeouts)
    assert best_url in {"https://fast.rpc/evm", "https://primary.rpc/evm"}


# --------------------------------------------------------------------------- Iteration 2 Regression Tests


def test_testnet_1leg_blocked_pair_exec10_no_unhedged_leg_and_ctxs_fail_closed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Reviewer #1 & Challenger Low #2: THIN/BTC 1-leg-blocked pair scales BTC down to 0 via EXEC-10,
    while held THIN still allows reduce_only closes; asset_ctxs fetch outage fails closed."""
    cli_mod = _load_script("scripts/analytics/run_hl_testnet_executor.py", "run_hl_testnet_executor_r2_wl")
    sa_path = tmp_path / "stat_arb.json"
    sa_path.write_text(
        json.dumps(
            {
                "equity_usd": 100_000.0,
                "positions": {
                    "THIN/BTC": {
                        "coin_a": "THIN",
                        "coin_b": "BTC",
                        "sign_a": 1.0,
                        "notional_a_usd": 5_000.0,
                        "notional_b_usd": 5_000.0,
                    },
                },
            }
        ),
        encoding="utf-8",
    )

    monkeypatch.delenv("HL_TESTNET_ALLOW_COINS", raising=False)
    monkeypatch.delenv("HL_TESTNET_BLOCKED_COINS", raising=False)
    monkeypatch.delenv("HL_TESTNET_ACCOUNT_ADDRESS", raising=False)
    monkeypatch.delenv("HL_TESTNET_PRIVATE_KEY", raising=False)
    monkeypatch.setattr(cli_mod, "_load_dotenv", lambda _p: None)
    monkeypatch.setattr(
        ex,
        "fetch_testnet_meta",
        lambda _c: {
            "BTC": ex.AssetSpec("BTC", sz_decimals=5, max_leverage=40),
            "THIN": ex.AssetSpec("THIN", sz_decimals=1, max_leverage=5),
        },
    )
    now = 1_796_000_000_000
    monkeypatch.setattr(
        ex,
        "fetch_testnet_book_tops_and_depth",
        lambda _c, coins, open_orders=None: (
            {
                "BTC": (99_990.0, 100_010.0, now),
                "THIN": (10.0, 10.005, now),
            },
            {
                "BTC": (500_000.0, 500_000.0),
                "THIN": (200.0, 200.0),
            },
        ),
    )
    ctxs = {
        "BTC": risk.AssetCtx(100_000.0, 100_000.0, 100_000.0, 1.0, 500_000_000.0, 100_000_000.0),
        "THIN": risk.AssetCtx(10.0, 10.0, 10.0, 1.0, 5_000_000.0, 1_000_000.0),
    }
    monkeypatch.setattr(cli_mod.risk, "fetch_testnet_asset_ctxs", lambda _c: ctxs)
    monkeypatch.setattr(ex, "fetch_testnet_funding_apr", lambda _c: {})
    monkeypatch.setattr(cli_mod.time, "time", lambda: now / 1000.0)

    runner = CliRunner()
    res = runner.invoke(
        cli_mod.app,
        [
            "--stat-arb-state-json",
            str(sa_path),
            "--signal-source",
            "stat_arb",
            "--hwm-state",
            str(tmp_path / "hwm.json"),
            "--mm-audit-log",
            str(tmp_path / "mm.jsonl"),
            "--onchain-events-json",
            str(tmp_path / "onchain.json"),
        ],
    )
    assert res.exit_code == 0, res.output
    out = json.loads(res.output)
    assert out["placed_count"] == 0
    assert out["sample_orders"] == []

    # Held THIN position can still be reduced/closed (reduce_only=True) even when THIN is liq_blocked
    sa_empty = tmp_path / "stat_arb_empty.json"
    sa_empty.write_text(json.dumps({"equity_usd": 100_000.0, "positions": {}}), encoding="utf-8")
    monkeypatch.setenv("HL_TESTNET_ACCOUNT_ADDRESS", "0x000000000000000000000000000000000000dEaD")
    monkeypatch.setattr(
        ex,
        "fetch_testnet_account",
        lambda _c, _addr: ex.AccountSnapshot(
            equity_usd=10_000.0,
            free_margin_usd=9_000.0,
            positions_sz={"THIN": 50.0},
            position_notional_usd={"THIN": 500.0},
            open_orders=[],
            observed_at_ms=now,
        ),
    )
    monkeypatch.setattr(cli_mod.pta, "fetch_all_user_ledger_updates", lambda _c, _a: [])
    monkeypatch.setattr(cli_mod.pta, "net_external_usdc_flow_usd", lambda _l, _a: 10_000.0)
    res_close = runner.invoke(
        cli_mod.app,
        [
            "--stat-arb-state-json",
            str(sa_empty),
            "--signal-source",
            "stat_arb",
            "--hwm-state",
            str(tmp_path / "hwm_close.json"),
            "--mm-audit-log",
            str(tmp_path / "mm.jsonl"),
            "--onchain-events-json",
            str(tmp_path / "onchain.json"),
        ],
    )
    assert res_close.exit_code == 0, res_close.output
    out_close = json.loads(res_close.output)
    assert out_close["placed_count"] == 1
    assert out_close["sample_orders"][0]["coin"] == "THIN"
    assert out_close["sample_orders"][0]["reduce_only"] is True
    assert out_close["sample_orders"][0]["side"] == "sell"

    # asset_ctxs fetch failure fails closed when use_liquidity_whitelist=True and vol/OI gates > 0
    monkeypatch.delenv("HL_TESTNET_ACCOUNT_ADDRESS", raising=False)
    sa_btc_eth = tmp_path / "stat_arb_btc_eth.json"
    sa_btc_eth.write_text(
        json.dumps(
            {
                "equity_usd": 100_000.0,
                "positions": {
                    "BTC/THIN": {
                        "coin_a": "BTC",
                        "coin_b": "THIN",
                        "sign_a": 1.0,
                        "notional_a_usd": 5_000.0,
                        "notional_b_usd": 5_000.0,
                    }
                },
            }
        ),
        encoding="utf-8",
    )

    def _raise_ctx(_c):
        raise httpx.ConnectError("asset_ctxs down")

    monkeypatch.setattr(cli_mod.risk, "fetch_testnet_asset_ctxs", _raise_ctx)
    res_fail_closed = runner.invoke(
        cli_mod.app,
        [
            "--stat-arb-state-json",
            str(sa_btc_eth),
            "--signal-source",
            "stat_arb",
            "--hwm-state",
            str(tmp_path / "hwm_fc.json"),
            "--mm-audit-log",
            str(tmp_path / "mm.jsonl"),
            "--onchain-events-json",
            str(tmp_path / "onchain.json"),
        ],
    )
    assert res_fail_closed.exit_code == 0, res_fail_closed.output
    out_fc = json.loads(res_fail_closed.output)
    assert out_fc["placed_count"] == 0


def test_testnet_composite_spot_perp_stat_arb_preserves_hedges_on_shared_cancel_and_alt_cap(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Challenger #1: spot_perp hedge signs & net delta stay invariant when shared coin nets to 0 or alt-cap pins."""
    cli_mod = _load_script("scripts/analytics/run_hl_testnet_executor.py", "run_hl_testnet_executor_r2_comp")
    sp_path = tmp_path / "spot_perp.json"
    sa_path = tmp_path / "stat_arb.json"
    now = 1_796_000_000_000

    monkeypatch.delenv("HL_TESTNET_ALLOW_COINS", raising=False)
    monkeypatch.delenv("HL_TESTNET_BLOCKED_COINS", raising=False)
    monkeypatch.delenv("HL_TESTNET_ACCOUNT_ADDRESS", raising=False)
    monkeypatch.delenv("HL_TESTNET_PRIVATE_KEY", raising=False)
    monkeypatch.setattr(cli_mod, "_load_dotenv", lambda _p: None)
    monkeypatch.setattr(
        ex,
        "fetch_testnet_meta",
        lambda _c: {
            "BTC": ex.AssetSpec("BTC", sz_decimals=5, max_leverage=40),
            "ETH": ex.AssetSpec("ETH", sz_decimals=4, max_leverage=25),
            "SOL": ex.AssetSpec("SOL", sz_decimals=2, max_leverage=20),
            "HYPE": ex.AssetSpec("HYPE", sz_decimals=2, max_leverage=10),
            "AVAX": ex.AssetSpec("AVAX", sz_decimals=2, max_leverage=10),
        },
    )
    monkeypatch.setattr(
        ex,
        "fetch_testnet_book_tops_and_depth",
        lambda _c, coins, open_orders=None: (
            {c: (100.0, 100.05, now) for c in coins},
            {c: (500_000.0, 500_000.0) for c in coins},
        ),
    )
    monkeypatch.setattr(
        cli_mod.risk,
        "fetch_testnet_asset_ctxs",
        lambda _c: {
            c: risk.AssetCtx(100.0, 100.0, 10.0, 1.0, 100_000_000.0, 30_000_000.0)
            for c in ("BTC", "ETH", "SOL", "HYPE", "AVAX")
        },
    )
    monkeypatch.setattr(ex, "fetch_testnet_funding_apr", lambda _c: {})

    captured: dict[str, Any] = {}
    monkeypatch.setattr(
        ex,
        "execute_rebalance_cycle",
        lambda account, valid_targets, meta, bbo, adapter, **kwargs: captured.update({"valid_targets": dict(valid_targets)})
        or {"status": "ok", "placed_count": 0, "orders": []},
    )
    runner = CliRunner()

    # Case 1: shared coin SOL nets to 0 (-0.05 + 0.05 = 0)
    sp_path.write_text(
        json.dumps(
            {
                "equity_usd": 100_000.0,
                "positions": {
                    "ETH": {"base_symbol": "ETH", "direction": "forward", "perp_notional_usd": 15_000.0},
                    "SOL": {"base_symbol": "SOL", "direction": "forward", "perp_notional_usd": 5_000.0},
                },
            }
        ),
        encoding="utf-8",
    )
    sa_path.write_text(
        json.dumps(
            {
                "equity_usd": 100_000.0,
                "positions": {
                    "SOL/BTC": {
                        "coin_a": "SOL",
                        "coin_b": "BTC",
                        "sign_a": 1.0,
                        "notional_a_usd": 5_000.0,
                        "notional_b_usd": 5_000.0,
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    res1 = runner.invoke(
        cli_mod.app,
        [
            "--signal-source",
            "spot_perp+stat_arb",
            "--spot-perp-state-json",
            str(sp_path),
            "--stat-arb-state-json",
            str(sa_path),
            "--neutralize-net",
            "--hwm-state",
            str(tmp_path / "hwm1.json"),
            "--mm-audit-log",
            str(tmp_path / "mm.jsonl"),
            "--onchain-events-json",
            str(tmp_path / "onchain.json"),
        ],
    )
    assert res1.exit_code == 0, res1.output
    assert captured["valid_targets"] == pytest.approx({"ETH": -0.15, "BTC": -0.05})
    assert sum(captured["valid_targets"].values()) == pytest.approx(-0.20)

    # Case 2: max_alt_coin_weight=0.05 pins AVAX (0.10 -> 0.05) without distorting ETH (-0.15) or HYPE (+0.05)
    sp_path.write_text(
        json.dumps(
            {
                "equity_usd": 100_000.0,
                "positions": {
                    "ETH": {"base_symbol": "ETH", "direction": "forward", "perp_notional_usd": 15_000.0},
                    "HYPE": {"base_symbol": "HYPE", "direction": "reverse", "perp_notional_usd": 5_000.0},
                },
            }
        ),
        encoding="utf-8",
    )
    sa_path.write_text(
        json.dumps(
            {
                "equity_usd": 100_000.0,
                "positions": {
                    "AVAX/BTC": {
                        "coin_a": "AVAX",
                        "coin_b": "BTC",
                        "sign_a": 1.0,
                        "notional_a_usd": 10_000.0,
                        "notional_b_usd": 10_000.0,
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    res2 = runner.invoke(
        cli_mod.app,
        [
            "--signal-source",
            "spot_perp+stat_arb",
            "--spot-perp-state-json",
            str(sp_path),
            "--stat-arb-state-json",
            str(sa_path),
            "--max-alt-coin-weight",
            "0.05",
            "--neutralize-net",
            "--hwm-state",
            str(tmp_path / "hwm2.json"),
            "--mm-audit-log",
            str(tmp_path / "mm.jsonl"),
            "--onchain-events-json",
            str(tmp_path / "onchain.json"),
        ],
    )
    assert res2.exit_code == 0, res2.output
    assert captured["valid_targets"] == pytest.approx({"ETH": -0.15, "HYPE": 0.05, "AVAX": 0.05, "BTC": -0.05})
    assert sum(captured["valid_targets"].values()) == pytest.approx(-0.10)


def test_risk_probe_uses_hl_spot_perp_paper_path(tmp_path: Path) -> None:
    """E2E M_TIER2 Finding: run_hl_testnet_risk_probe.py points to hl_spot_perp_paper/state.json."""
    src = (Path(__file__).resolve().parents[1] / "scripts/analytics/run_hl_testnet_risk_probe.py").read_text(
        encoding="utf-8"
    )
    assert "hl_spot_perp_paper" in src
    assert "hl_spot_perp_arb" not in src


def test_unquoted_orphan_stop_loss_unwinds_despite_orphan_target_weights(tmp_path: Path) -> None:
    """Challenger #2: stopped-out unquoted orphan emits reduce_only unwind even with non-zero orphan_target_weights."""
    now = 1_796_000_000_000
    meta = {
        "ORPH": ex.AssetSpec("ORPH", sz_decimals=1, max_leverage=5),
        "ETH": ex.AssetSpec("ETH", sz_decimals=4, max_leverage=25),
        "BTC": ex.AssetSpec("BTC", sz_decimals=5, max_leverage=40),
    }
    bbo = {
        "ETH": (1999.8, 2000.2, now),
        "BTC": (99_990.0, 100_010.0, now),
    }
    acct = ex.AccountSnapshot(
        equity_usd=10_000.0,
        free_margin_usd=8_000.0,
        positions_sz={"ORPH": 10.0},
        position_notional_usd={"ORPH": 1_000.0},
        position_unrealized_pnl_usd={"ORPH": -200.0},  # -2.0% <= -1.5% NAV
        open_orders=[],
        observed_at_ms=now,
    )
    limits = ex.RiskLimits(max_coin_unrealized_loss_pct_equity=1.5, min_entry_top5_depth_usd=0.0)
    res = ex.execute_rebalance_cycle(
        acct,
        {"ETH": 0.20, "BTC": -0.20},
        meta,
        bbo,
        ex.DryRunAdapter(),
        limits=limits,
        now_ms=now,
        reference_px={"ORPH": 100.0},
        orphan_target_weights={"ORPH": 0.10, "ETH": 0.20, "BTC": -0.20},
    )
    assert "ORPH" in res["coin_stop_loss_triggered"]
    orph_orders = [o for o in res["orders"] if o["coin"] == "ORPH"]
    assert len(orph_orders) >= 1
    assert all(o["reduce_only"] is True and o["side"] == "sell" for o in orph_orders)
    assert sum(o["sz"] for o in orph_orders) == pytest.approx(10.0)


def test_passive_alo_limit_px_collar_tiny_ref_px_returns_none() -> None:
    """Challenger #5: tiny ref_px rounding to 0 at sz_decimals=6 returns None instead of raising ValueError."""
    spec_dec6 = ex.AssetSpec("DEC6", sz_decimals=6, max_leverage=5)
    px = ex._passive_alo_limit_px(
        "DEC6",
        "buy",
        10.0,
        11.0,
        spec_dec6,
        reduce_only=True,
        ref_px=0.0001,
        max_collar_pct=3.0,
    )
    assert px is None


def test_stat_arb_missing_mark_and_crossed_or_locked_book_no_crash(tmp_path: Path) -> None:
    """Reviewer #2 & Challenger Low #1: missing open-position mark and locked/crossed books never crash."""
    from hl_quant import hl_mm_avellaneda_stoikov as mm

    t0 = 1_796_000_000_000
    sa_dir = tmp_path / "sa_missing_mark"
    sa_a, sa_b = _mean_reverting_pair(last_spread=-0.035, noise_sd=0.005)
    cfg = sa.StatArbPaperConfig(use_alo_maker=True)

    # Open ARB/OP first
    r1 = sa.run_stat_arb_paper_tick(
        state_dir=sa_dir,
        cfg=cfg,
        now_ms=t0,
        pairs=(("ARB", "OP"),),
        candle_closes={"ARB": sa_a, "OP": sa_b},
        live_marks={"ARB": sa_a[-1], "OP": sa_b[-1]},
    )
    assert "ARB/OP" in r1["state"]["positions"]

    # Tick 2: ARB missing from candle_closes and live_marks -> must NOT raise ValueError in step 3
    r2 = sa.run_stat_arb_paper_tick(
        state_dir=sa_dir,
        cfg=cfg,
        now_ms=t0 + 3_600_000,
        pairs=(("ARB", "OP"),),
        candle_closes={"OP": sa_b},
        live_marks={"OP": 2.0},
    )
    assert r2["status"] == "ok"
    assert "ARB/OP" in r2["state"]["positions"]

    # Real locked tuple book & crossed L2BookSnapshot both return post_only_safe=False cleanly
    locked_books = {
        "ARB": ([(100.0, 50.0)], [(100.0, 50.0)]),
        "OP": ([(99.9, 50.0)], [(100.1, 50.0)]),
    }
    q_a, q_b, _, _ = sa._quote_alo_pair_legs(
        "ARB",
        "OP",
        "buy",
        "sell",
        10_000.0,
        10_000.0,
        marks={"ARB": 100.0, "OP": 100.0},
        hl_quotes={},
        l2_books=locked_books,
        book_fetcher=None,
        http_client=None,
        live_marks_provided=True,
        info_url=sa.HL_INFO_URL,
        cfg=cfg,
        ts_ms=t0,
        reduce_only=False,
        l2_cache={},
    )
    assert q_a.post_only_safe is False
    assert q_a.halt_reason == "invalid_or_crossed_book"

    crossed_snap = mm.L2BookSnapshot("ARB", t0, 101.0, 100.0, 10.0, 10.0, 0.0, 100.5, 100.5, -10.0)
    q_cross, _, _, _ = sa._quote_alo_pair_legs(
        "ARB",
        "OP",
        "buy",
        "sell",
        10_000.0,
        10_000.0,
        marks={"ARB": 100.5, "OP": 100.0},
        hl_quotes={},
        l2_books={"ARB": crossed_snap, "OP": locked_books["OP"]},
        book_fetcher=None,
        http_client=None,
        live_marks_provided=True,
        info_url=sa.HL_INFO_URL,
        cfg=cfg,
        ts_ms=t0,
        reduce_only=False,
        l2_cache={},
    )
    assert q_cross.post_only_safe is False
    assert q_cross.halt_reason == "invalid_or_crossed_book"


def test_stat_arb_negative_margin_locked_conservation_and_no_phantom_drain(tmp_path: Path) -> None:
    """Challenger #3: adverse MTM below initial margin settles into free_cash with zero phantom drain."""
    t0 = 1_796_000_000_000
    sa_dir = tmp_path / "sa_neg_margin"
    sa_a, sa_b = _mean_reverting_pair(last_spread=-0.035, noise_sd=0.005)
    cfg = sa.StatArbPaperConfig(
        starting_capital_usd=100_000.0,
        slot_notional_usd=20_000.0,
        per_leg_leverage=10.0,
        stop_z=100.0,
        enable_cointegration_break_exit=False,
        enable_vol_jump_exit=False,
        enable_vol_scaled_sizing=False,
        max_tick_nav_jump_pct=50.0,
        idle_cash_lending_apr_pct=0.0,
        enable_treasury_auto_sweep=True,
    )
    r1 = sa.run_stat_arb_paper_tick(
        state_dir=sa_dir,
        cfg=cfg,
        now_ms=t0,
        pairs=(("HYPE", "SOL"),),
        candle_closes={"HYPE": sa_a, "SOL": sa_b},
        live_marks={"HYPE": sa_a[-1], "SOL": sa_b[-1]},
    )
    assert "HYPE/SOL" in r1["state"]["positions"]

    # Tick 2: -25% move on HYPE (-$5,000 MTM > $4,000 pair_margin) -> margin_locked_usd clamped to 0.0
    px_drop = sa_a[-1] * 0.75
    r2 = sa.run_stat_arb_paper_tick(
        state_dir=sa_dir,
        cfg=cfg,
        now_ms=t0 + 3_600_000,
        pairs=(("HYPE", "SOL"),),
        candle_closes={"HYPE": sa_a[:-1] + [px_drop], "SOL": sa_b},
        live_marks={"HYPE": px_drop, "SOL": sa_b[-1]},
    )
    st2 = r2["state"]
    assert "HYPE/SOL" in st2["positions"]
    assert st2["positions"]["HYPE/SOL"]["margin_locked_usd"] == 0.0
    locked2 = sum(p["margin_locked_usd"] for p in st2["positions"].values())
    assert locked2 == 0.0
    assert st2["free_cash_usd"] + st2["swept_treasury_usd"] + locked2 == pytest.approx(st2["equity_usd"], abs=0.02)

    # Tick 3: flat prices -> equity MUST stay flat (zero phantom drain)
    r3 = sa.run_stat_arb_paper_tick(
        state_dir=sa_dir,
        cfg=cfg,
        now_ms=t0 + 2 * 3_600_000,
        pairs=(("HYPE", "SOL"),),
        candle_closes={"HYPE": sa_a[:-1] + [px_drop], "SOL": sa_b},
        live_marks={"HYPE": px_drop, "SOL": sa_b[-1]},
    )
    st3 = r3["state"]
    assert "HYPE/SOL" in st3["positions"]
    locked3 = sum(p["margin_locked_usd"] for p in st3["positions"].values())
    assert locked3 == 0.0
    assert st3["free_cash_usd"] + st3["swept_treasury_usd"] + locked3 == pytest.approx(st3["equity_usd"], abs=0.02)
    assert st3["equity_usd"] == pytest.approx(st2["equity_usd"], abs=0.02)


def test_stat_arb_entry_hurdle_uses_full_2leg_rt_cost(tmp_path: Path) -> None:
    """Challenger #4: entry 2x rt_cost hurdle uses 4 * one_way_bps (12 bps at 1.5 bps) matching exit TP."""
    t0 = 1_796_000_000_000
    # Construct spread with std ~ 5.41 bps (0.000541) and z = -2.2 -> exp_gross_bps = 2.1 * 5.41 = 11.36 bps
    # Old buggy hurdle was 2 * 3.0 = 6.0 bps (would open); full 2-leg RT hurdle is 2 * 6.0 = 12.0 bps (rejects!)
    base = np.array([0.00054 if i % 2 == 0 else -0.00054 for i in range(59)], dtype=float)
    sd = float(np.std(base, ddof=1))
    mu = float(np.mean(base))
    last = mu - 2.2 * sd
    sa_px = (100.0 * np.exp(np.append(base, last))).tolist()
    sb_px = [100.0] * 60
    cfg = sa.StatArbPaperConfig(use_alo_maker=True, maker_fee_bps=1.5, min_tp_cost_mult=2.0)
    res = sa.run_stat_arb_paper_tick(
        state_dir=tmp_path / "sa_2leg_rt",
        cfg=cfg,
        now_ms=t0,
        pairs=(("HYPE", "SOL"),),
        candle_closes={"HYPE": sa_px, "SOL": sb_px},
        live_marks={"HYPE": sa_px[-1], "SOL": sb_px[-1]},
    )
    assert res["state"]["positions"] == {}
    assert res["state"]["gate_rejections"].get("roe_hurdle", 0) >= 1


def test_hyperevm_invalid_rpc_url_does_not_open_httpx_client(monkeypatch: pytest.MonkeyPatch) -> None:
    """Reviewer #3: run_hyperevm_defi_scan validates URL before instantiating httpx.Client."""
    instantiated = {"count": 0}
    orig_client = evm.httpx.Client

    class _SpyClient(orig_client):
        def __init__(self, *args, **kwargs):
            instantiated["count"] += 1
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(evm.httpx, "Client", _SpyClient)
    with pytest.raises(ValueError, match="http"):
        evm.run_hyperevm_defi_scan(rpc_url="ws://invalid-scheme:8545")
    assert instantiated["count"] == 0


def test_stat_arb_legacy_swept_to_treasury_migration(tmp_path: Path) -> None:
    """Reviewer #4: legacy swept_to_treasury_usd / pooled_treasury_usd is preserved on load."""
    t0 = 1_796_000_000_000
    sa_dir = tmp_path / "sa_legacy"
    sa_dir.mkdir(parents=True)
    (sa_dir / "state.json").write_text(
        json.dumps(
            {
                "starting_capital_usd": 100_000.0,
                "equity_usd": 100_000.0,
                "free_cash_usd": 0.0,
                "swept_to_treasury_usd": 100_000.0,
                "positions": {},
                "last_tick_ms": t0 - 24 * 3_600_000,
            }
        ),
        encoding="utf-8",
    )
    calm_a = [100.0 + (0.1 if i % 2 == 0 else -0.1) for i in range(60)]
    calm_b = [100.0] * 60
    res = sa.run_stat_arb_paper_tick(
        state_dir=sa_dir,
        cfg=sa.StatArbPaperConfig(idle_cash_lending_apr_pct=0.0),
        now_ms=t0,
        pairs=(("HYPE", "SOL"),),
        candle_closes={"HYPE": calm_a, "SOL": calm_b},
        live_marks={"HYPE": calm_a[-1], "SOL": calm_b[-1]},
    )
    assert res["state"]["swept_treasury_usd"] == pytest.approx(100_000.0)
    assert res["state"]["equity_usd"] == pytest.approx(100_000.0)


# --------------------------------------------------------------------------- Iteration 3 Regression Tests (Challenger R2)


def test_testnet_composite_broken_stat_arb_pair_preserves_spot_perp_hedges_and_blocks_naked_leg(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Challenger R2 Bugs 1 & 2 (1B-comp-scale & 1B-comp-mask):
    Pair-level pre-filtering drops broken THIN/BTC before neutralization so spot_perp hedges
    stay intact and masked net offsets never open an unhedged BTC leg."""
    cli_mod = _load_script("scripts/analytics/run_hl_testnet_executor.py", "run_hl_testnet_executor_r3_comp")
    sp_path = tmp_path / "spot_perp.json"
    sa_path = tmp_path / "stat_arb.json"
    now = 1_796_000_000_000

    monkeypatch.delenv("HL_TESTNET_ALLOW_COINS", raising=False)
    monkeypatch.delenv("HL_TESTNET_BLOCKED_COINS", raising=False)
    monkeypatch.delenv("HL_TESTNET_ACCOUNT_ADDRESS", raising=False)
    monkeypatch.delenv("HL_TESTNET_PRIVATE_KEY", raising=False)
    monkeypatch.setattr(cli_mod, "_load_dotenv", lambda _p: None)
    monkeypatch.setattr(cli_mod.time, "time", lambda: now / 1000.0)
    monkeypatch.setattr(
        ex,
        "fetch_testnet_meta",
        lambda _c: {
            "BTC": ex.AssetSpec("BTC", sz_decimals=5, max_leverage=40),
            "ETH": ex.AssetSpec("ETH", sz_decimals=4, max_leverage=25),
            "THIN": ex.AssetSpec("THIN", sz_decimals=1, max_leverage=5),
        },
    )
    monkeypatch.setattr(
        ex,
        "fetch_testnet_book_tops_and_depth",
        lambda _c, coins, open_orders=None: (
            {
                "BTC": (99_990.0, 100_010.0, now),
                "ETH": (2_499.8, 2_500.2, now),
                "THIN": (10.0, 10.005, now),
            },
            {
                "BTC": (500_000.0, 500_000.0),
                "ETH": (500_000.0, 500_000.0),
                "THIN": (50_000.0, 50_000.0),
            },
        ),
    )
    ctxs = {
        "BTC": risk.AssetCtx(100_000.0, 100_000.0, 10.0, 1.0, 500_000_000.0, 100_000_000.0),
        "ETH": risk.AssetCtx(2_500.0, 2_500.0, 10.0, 1.0, 300_000_000.0, 80_000_000.0),
        "THIN": risk.AssetCtx(10.0, 10.0, 10.0, 1.0, 1_000_000.0, 200_000.0),  # fails 24h vol/OI gate
    }
    monkeypatch.setattr(cli_mod.risk, "fetch_testnet_asset_ctxs", lambda _c: ctxs)
    monkeypatch.setattr(ex, "fetch_testnet_funding_apr", lambda _c: {})

    runner = CliRunner()

    # Bug 1 (1B-comp-scale): spot_perp ETH=-0.15 + stat_arb THIN=+0.05, BTC=-0.05
    sp_path.write_text(
        json.dumps(
            {
                "equity_usd": 100_000.0,
                "positions": {"ETH": {"base_symbol": "ETH", "direction": "forward", "perp_notional_usd": 15_000.0}},
            }
        ),
        encoding="utf-8",
    )
    sa_path.write_text(
        json.dumps(
            {
                "equity_usd": 100_000.0,
                "positions": {
                    "THIN/BTC": {
                        "coin_a": "THIN",
                        "coin_b": "BTC",
                        "sign_a": 1.0,
                        "notional_a_usd": 5_000.0,
                        "notional_b_usd": 5_000.0,
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    res1 = runner.invoke(
        cli_mod.app,
        [
            "--signal-source",
            "spot_perp+stat_arb",
            "--spot-perp-state-json",
            str(sp_path),
            "--stat-arb-state-json",
            str(sa_path),
            "--simulated-equity-usd",
            "10000",
            "--neutralize-net",
            "--hwm-state",
            str(tmp_path / "hwm1.json"),
            "--mm-audit-log",
            str(tmp_path / "mm.jsonl"),
            "--onchain-events-json",
            str(tmp_path / "onchain.json"),
        ],
    )
    assert res1.exit_code == 0, res1.output
    out1 = json.loads(res1.output)
    assert out1["placed_count"] >= 1
    assert all(o["coin"] == "ETH" and o["side"] == "sell" and o["reduce_only"] is False for o in out1["sample_orders"])
    assert sum(float(o["notional_usd"]) for o in out1["sample_orders"]) == pytest.approx(1500.0, abs=5.0)
    assert not any(o["coin"] in {"THIN", "BTC"} for o in out1["sample_orders"])

    # Bug 2 (1B-comp-mask): spot_perp ETH=-0.10 + stat_arb THIN=-0.05, BTC=+0.05
    sp_path.write_text(
        json.dumps(
            {
                "equity_usd": 100_000.0,
                "positions": {"ETH": {"base_symbol": "ETH", "direction": "forward", "perp_notional_usd": 10_000.0}},
            }
        ),
        encoding="utf-8",
    )
    sa_path.write_text(
        json.dumps(
            {
                "equity_usd": 100_000.0,
                "positions": {
                    "THIN/BTC": {
                        "coin_a": "THIN",
                        "coin_b": "BTC",
                        "sign_a": -1.0,
                        "notional_a_usd": 5_000.0,
                        "notional_b_usd": 5_000.0,
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    res2 = runner.invoke(
        cli_mod.app,
        [
            "--signal-source",
            "spot_perp+stat_arb",
            "--spot-perp-state-json",
            str(sp_path),
            "--stat-arb-state-json",
            str(sa_path),
            "--simulated-equity-usd",
            "10000",
            "--neutralize-net",
            "--hwm-state",
            str(tmp_path / "hwm2.json"),
            "--mm-audit-log",
            str(tmp_path / "mm.jsonl"),
            "--onchain-events-json",
            str(tmp_path / "onchain.json"),
        ],
    )
    assert res2.exit_code == 0, res2.output
    out2 = json.loads(res2.output)
    assert out2["placed_count"] >= 1
    assert all(o["coin"] == "ETH" and o["side"] == "sell" and o["reduce_only"] is False for o in out2["sample_orders"])
    assert sum(float(o["notional_usd"]) for o in out2["sample_orders"]) == pytest.approx(1000.0, abs=5.0)
    assert not any(o["coin"] in {"THIN", "BTC"} for o in out2["sample_orders"])


def test_testnet_multipair_small_pair_and_shared_coin_broken_pair_prefilter(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Challenger R2 Bug 3 (1B-two-pairs, 1B-small, shared-coin & unquoted pair):
    Broken THIN/BTC drops cleanly at pair level without halving healthy pairs, opening <=3% unhedged BTC,
    or damaging a valid SUI/BTC pair sharing BTC."""
    cli_mod = _load_script("scripts/analytics/run_hl_testnet_executor.py", "run_hl_testnet_executor_r3_sa")
    sa_path = tmp_path / "stat_arb.json"
    now = 1_796_000_000_000

    monkeypatch.delenv("HL_TESTNET_ALLOW_COINS", raising=False)
    monkeypatch.delenv("HL_TESTNET_BLOCKED_COINS", raising=False)
    monkeypatch.delenv("HL_TESTNET_ACCOUNT_ADDRESS", raising=False)
    monkeypatch.delenv("HL_TESTNET_PRIVATE_KEY", raising=False)
    monkeypatch.setattr(cli_mod, "_load_dotenv", lambda _p: None)
    monkeypatch.setattr(cli_mod.time, "time", lambda: now / 1000.0)
    monkeypatch.setattr(
        ex,
        "fetch_testnet_meta",
        lambda _c: {
            "BTC": ex.AssetSpec("BTC", sz_decimals=5, max_leverage=40),
            "SUI": ex.AssetSpec("SUI", sz_decimals=1, max_leverage=10),
            "AVAX": ex.AssetSpec("AVAX", sz_decimals=2, max_leverage=10),
            "THIN": ex.AssetSpec("THIN", sz_decimals=1, max_leverage=5),
            "UNQ": ex.AssetSpec("UNQ", sz_decimals=1, max_leverage=5),
        },
    )
    monkeypatch.setattr(
        ex,
        "fetch_testnet_book_tops_and_depth",
        lambda _c, coins, open_orders=None: (
            {
                c: ((10.0, None, now) if c == "UNQ" else (99_990.0, 100_010.0, now) if c == "BTC" else (10.0, 10.005, now))
                for c in coins
            },
            {
                c: ((0.0, 0.0) if c == "UNQ" else (500_000.0, 500_000.0))
                for c in coins
            },
        ),
    )
    ctxs = {
        "BTC": risk.AssetCtx(100_000.0, 100_000.0, 10.0, 1.0, 500_000_000.0, 100_000_000.0),
        "SUI": risk.AssetCtx(10.0, 10.0, 10.0, 1.0, 120_000_000.0, 35_000_000.0),
        "AVAX": risk.AssetCtx(10.0, 10.0, 10.0, 1.0, 110_000_000.0, 30_000_000.0),
        "UNQ": risk.AssetCtx(10.0, 10.0, 10.0, 1.0, 110_000_000.0, 30_000_000.0),
        "THIN": risk.AssetCtx(10.0, 10.0, 10.0, 1.0, 1_000_000.0, 200_000.0),
    }
    monkeypatch.setattr(cli_mod.risk, "fetch_testnet_asset_ctxs", lambda _c: ctxs)
    monkeypatch.setattr(ex, "fetch_testnet_funding_apr", lambda _c: {})

    runner = CliRunner()

    # 1. Multi-pair (1B-two-pairs): SUI/AVAX (+0.05/-0.05) + THIN/BTC (+0.05/-0.05)
    sa_path.write_text(
        json.dumps(
            {
                "equity_usd": 100_000.0,
                "positions": {
                    "SUI/AVAX": {
                        "coin_a": "SUI",
                        "coin_b": "AVAX",
                        "sign_a": 1.0,
                        "notional_a_usd": 5_000.0,
                        "notional_b_usd": 5_000.0,
                    },
                    "THIN/BTC": {
                        "coin_a": "THIN",
                        "coin_b": "BTC",
                        "sign_a": 1.0,
                        "notional_a_usd": 5_000.0,
                        "notional_b_usd": 5_000.0,
                    },
                },
            }
        ),
        encoding="utf-8",
    )
    res_two = runner.invoke(
        cli_mod.app,
        [
            "--stat-arb-state-json",
            str(sa_path),
            "--signal-source",
            "stat_arb",
            "--simulated-equity-usd",
            "10000",
            "--hwm-state",
            str(tmp_path / "hwm_two.json"),
            "--mm-audit-log",
            str(tmp_path / "mm.jsonl"),
            "--onchain-events-json",
            str(tmp_path / "onchain.json"),
        ],
    )
    assert res_two.exit_code == 0, res_two.output
    out_two = json.loads(res_two.output)
    assert out_two["placed_count"] == 2
    by_coin_two = {o["coin"]: o for o in out_two["sample_orders"]}
    assert set(by_coin_two.keys()) == {"SUI", "AVAX"}
    assert by_coin_two["SUI"]["side"] == "buy" and by_coin_two["SUI"]["notional_usd"] == pytest.approx(500.0, abs=5.0)
    assert by_coin_two["AVAX"]["side"] == "sell" and by_coin_two["AVAX"]["notional_usd"] == pytest.approx(500.0, abs=5.0)

    # 2. Small pair (1B-small): THIN/BTC (+0.025/-0.025 <= 3% net_tol) -> zero orders
    sa_path.write_text(
        json.dumps(
            {
                "equity_usd": 100_000.0,
                "positions": {
                    "THIN/BTC": {
                        "coin_a": "THIN",
                        "coin_b": "BTC",
                        "sign_a": 1.0,
                        "notional_a_usd": 2_500.0,
                        "notional_b_usd": 2_500.0,
                    },
                },
            }
        ),
        encoding="utf-8",
    )
    res_small = runner.invoke(
        cli_mod.app,
        [
            "--stat-arb-state-json",
            str(sa_path),
            "--signal-source",
            "stat_arb",
            "--simulated-equity-usd",
            "10000",
            "--hwm-state",
            str(tmp_path / "hwm_small.json"),
            "--mm-audit-log",
            str(tmp_path / "mm.jsonl"),
            "--onchain-events-json",
            str(tmp_path / "onchain.json"),
        ],
    )
    assert res_small.exit_code == 0, res_small.output
    out_small = json.loads(res_small.output)
    assert out_small["placed_count"] == 0
    assert out_small["sample_orders"] == []

    # 3. Unquoted one-sided pair UNQ/BTC alongside SUI/AVAX -> UNQ/BTC dropped cleanly without distorting SUI/AVAX
    sa_path.write_text(
        json.dumps(
            {
                "equity_usd": 100_000.0,
                "positions": {
                    "SUI/AVAX": {
                        "coin_a": "SUI",
                        "coin_b": "AVAX",
                        "sign_a": 1.0,
                        "notional_a_usd": 5_000.0,
                        "notional_b_usd": 5_000.0,
                    },
                    "UNQ/BTC": {
                        "coin_a": "UNQ",
                        "coin_b": "BTC",
                        "sign_a": 1.0,
                        "notional_a_usd": 5_000.0,
                        "notional_b_usd": 5_000.0,
                    },
                },
            }
        ),
        encoding="utf-8",
    )
    res_unq = runner.invoke(
        cli_mod.app,
        [
            "--stat-arb-state-json",
            str(sa_path),
            "--signal-source",
            "stat_arb",
            "--simulated-equity-usd",
            "10000",
            "--hwm-state",
            str(tmp_path / "hwm_unq.json"),
            "--mm-audit-log",
            str(tmp_path / "mm.jsonl"),
            "--onchain-events-json",
            str(tmp_path / "onchain.json"),
        ],
    )
    assert res_unq.exit_code == 0, res_unq.output
    out_unq = json.loads(res_unq.output)
    assert out_unq["placed_count"] == 2
    assert {o["coin"] for o in out_unq["sample_orders"]} == {"SUI", "AVAX"}

    # 4. Shared coin (SUI/BTC + THIN/BTC) with BTC already held on account: SUI/BTC stays intact, THIN/BTC dropped
    sa_path.write_text(
        json.dumps(
            {
                "equity_usd": 100_000.0,
                "positions": {
                    "SUI/BTC": {
                        "coin_a": "SUI",
                        "coin_b": "BTC",
                        "sign_a": 1.0,
                        "notional_a_usd": 5_000.0,
                        "notional_b_usd": 5_000.0,
                    },
                    "THIN/BTC": {
                        "coin_a": "THIN",
                        "coin_b": "BTC",
                        "sign_a": 1.0,
                        "notional_a_usd": 5_000.0,
                        "notional_b_usd": 5_000.0,
                    },
                },
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("HL_TESTNET_ACCOUNT_ADDRESS", "0x000000000000000000000000000000000000dEaD")
    monkeypatch.setattr(
        ex,
        "fetch_testnet_account",
        lambda _c, _a: ex.AccountSnapshot(
            equity_usd=10_000.0,
            free_margin_usd=9_000.0,
            positions_sz={"SUI": 50.0, "BTC": -0.005},
            position_notional_usd={"SUI": 500.0, "BTC": -500.0},
            open_orders=[],
            observed_at_ms=now,
        ),
    )
    monkeypatch.setattr(cli_mod.pta, "fetch_all_user_ledger_updates", lambda _c, _a: [])
    monkeypatch.setattr(cli_mod.pta, "net_external_usdc_flow_usd", lambda _l, _a: 10_000.0)
    res_shared = runner.invoke(
        cli_mod.app,
        [
            "--stat-arb-state-json",
            str(sa_path),
            "--signal-source",
            "stat_arb",
            "--hwm-state",
            str(tmp_path / "hwm_shared.json"),
            "--mm-audit-log",
            str(tmp_path / "mm.jsonl"),
            "--onchain-events-json",
            str(tmp_path / "onchain.json"),
        ],
    )
    assert res_shared.exit_code == 0, res_shared.output
    out_shared = json.loads(res_shared.output)
    assert out_shared["target_weights"] == {"BTC": pytest.approx(-0.05), "SUI": pytest.approx(0.05)}
    assert out_shared["placed_count"] == 0


def test_risk_probe_spot_perp_preserves_hedge_signs_without_false_orphan_alert(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Challenger R2 Caveat: run_hl_testnet_risk_probe.py skips neutralize_target_weights for spot_perp
    so multi-coin spot_perp hedges retain negative signs and do not trigger false unmanaged orphan alerts."""
    rp_mod = _load_script("scripts/analytics/run_hl_testnet_risk_probe.py", "run_hl_testnet_risk_probe_r3")
    data_dir = tmp_path / "paper"
    sp_dir = data_dir / "hl_spot_perp_paper"
    sp_dir.mkdir(parents=True)
    (sp_dir / "state.json").write_text(
        json.dumps(
            {
                "equity_usd": 100_000.0,
                "positions": {
                    "ETH": {"base_symbol": "ETH", "direction": "forward", "perp_notional_usd": 15_000.0},
                    "SOL": {"base_symbol": "SOL", "direction": "forward", "perp_notional_usd": 5_000.0},
                },
            }
        ),
        encoding="utf-8",
    )
    now = 1_796_000_000_000
    monkeypatch.setenv("HL_TESTNET_ACCOUNT_ADDRESS", "0x000000000000000000000000000000000000dEaD")
    monkeypatch.delenv("HL_TESTNET_SIGNAL_SOURCE", raising=False)
    monkeypatch.setattr(rp_mod, "_load_dotenv", lambda _p: None)
    monkeypatch.setattr(
        rp_mod.ex,
        "fetch_testnet_account",
        lambda _c, _a: ex.AccountSnapshot(
            equity_usd=10_000.0,
            free_margin_usd=8_000.0,
            positions_sz={"ETH": -0.6, "SOL": -5.0},
            position_notional_usd={"ETH": -1_500.0, "SOL": -500.0},
            open_orders=[],
            observed_at_ms=now,
        ),
    )
    monkeypatch.setattr(
        rp_mod.risk,
        "fetch_testnet_asset_ctxs",
        lambda _c: {
            "ETH": risk.AssetCtx(2_500.0, 2_500.0, 10.0),
            "SOL": risk.AssetCtx(100.0, 100.0, 10.0),
        },
    )
    monkeypatch.setattr(
        rp_mod.risk,
        "fetch_book_sides",
        lambda _c, _coins, open_orders=None: {"ETH": "two_sided", "SOL": "empty"},
    )
    monkeypatch.setattr(
        rp_mod.ex,
        "fetch_testnet_meta",
        lambda _c: {
            "ETH": ex.AssetSpec("ETH", sz_decimals=4, max_leverage=25),
            "SOL": ex.AssetSpec("SOL", sz_decimals=2, max_leverage=20),
        },
    )
    monkeypatch.setattr(rp_mod.pta, "fetch_all_user_ledger_updates", lambda _c, _a: [])
    monkeypatch.setattr(rp_mod.pta, "net_external_usdc_flow_usd", lambda _l, _a: 10_000.0)

    out_json = data_dir / "hl_testnet_risk" / "latest.json"
    res = CliRunner().invoke(
        rp_mod.app,
        [
            "--hwm-state",
            str(data_dir / "hl_testnet_hwm.json"),
            "--metamodel-state",
            str(tmp_path / "missing_mm.json"),
            "--output-json",
            str(out_json),
        ],
    )
    assert res.exit_code == 0, res.output
    snap = json.loads(out_json.read_text(encoding="utf-8"))
    assert snap["unmanaged_orphan_positions"] == 0
    assert snap["orphan_positions"]["SOL"]["unmanaged"] is False


# --------------------------------------------------------------------------- Iteration 4 Regression Tests (Challenger R3)


def test_testnet_held_blocked_stat_arb_leg_caps_pair_and_preserves_spot_perp_hedges(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Challenger R3 Bug 1 (5C-2, 5C-5, Probe C):
    When an entry-blocked stat_arb leg is held same-direction, cap the pair to held notional
    when both legs are held same-direction (5C-2, Probe C) and drop the pair when either leg
    is not held same-direction (5C-5) so blocked legs never open unhedged BTC or wipe ETH via EXEC-10."""
    cli_mod = _load_script("scripts/analytics/run_hl_testnet_executor.py", "run_hl_testnet_executor_r4_b1")
    sp_path = tmp_path / "spot_perp.json"
    sa_path = tmp_path / "stat_arb.json"
    now = 1_796_000_000_000

    monkeypatch.setenv("HL_TESTNET_ACCOUNT_ADDRESS", "0x000000000000000000000000000000000000dEaD")
    monkeypatch.delenv("HL_TESTNET_ALLOW_COINS", raising=False)
    monkeypatch.delenv("HL_TESTNET_BLOCKED_COINS", raising=False)
    monkeypatch.delenv("HL_TESTNET_PRIVATE_KEY", raising=False)
    monkeypatch.setattr(cli_mod, "_load_dotenv", lambda _p: None)
    monkeypatch.setattr(cli_mod.time, "time", lambda: now / 1000.0)
    monkeypatch.setattr(cli_mod.pta, "fetch_all_user_ledger_updates", lambda _c, _a: [])
    monkeypatch.setattr(cli_mod.pta, "net_external_usdc_flow_usd", lambda _l, _a: 10_000.0)
    monkeypatch.setattr(
        ex,
        "fetch_testnet_meta",
        lambda _c: {
            "BTC": ex.AssetSpec("BTC", sz_decimals=5, max_leverage=40),
            "ETH": ex.AssetSpec("ETH", sz_decimals=4, max_leverage=25),
            "THIN": ex.AssetSpec("THIN", sz_decimals=1, max_leverage=5),
        },
    )
    monkeypatch.setattr(
        ex,
        "fetch_testnet_book_tops_and_depth",
        lambda _c, coins, open_orders=None: (
            {
                "BTC": (99_990.0, 100_010.0, now),
                "ETH": (2_499.8, 2_500.2, now),
                "THIN": (10.0, 10.005, now),
            },
            {
                "BTC": (500_000.0, 500_000.0),
                "ETH": (500_000.0, 500_000.0),
                "THIN": (50_000.0, 50_000.0),
            },
        ),
    )
    ctxs = {
        "BTC": risk.AssetCtx(100_000.0, 100_000.0, 10.0, 1.0, 500_000_000.0, 100_000_000.0),
        "ETH": risk.AssetCtx(2_500.0, 2_500.0, 10.0, 1.0, 300_000_000.0, 80_000_000.0),
        "THIN": risk.AssetCtx(10.0, 10.0, 10.0, 1.0, 1_000_000.0, 200_000.0),  # fails 24h vol/OI gate
    }
    monkeypatch.setattr(cli_mod.risk, "fetch_testnet_asset_ctxs", lambda _c: ctxs)
    monkeypatch.setattr(ex, "fetch_testnet_funding_apr", lambda _c: {})

    runner = CliRunner()

    # 1. 5C-2: THIN +$200 / BTC -$200 held -> +0.05/-0.05 target, THIN liq_blocked -> zero new BTC sells
    sa_path.write_text(
        json.dumps(
            {
                "equity_usd": 100_000.0,
                "positions": {
                    "THIN/BTC": {
                        "coin_a": "THIN",
                        "coin_b": "BTC",
                        "sign_a": 1.0,
                        "notional_a_usd": 5_000.0,
                        "notional_b_usd": 5_000.0,
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        ex,
        "fetch_testnet_account",
        lambda _c, _a: ex.AccountSnapshot(
            equity_usd=10_000.0,
            free_margin_usd=9_000.0,
            positions_sz={"THIN": 20.0, "BTC": -0.002},
            position_notional_usd={"THIN": 200.0, "BTC": -200.0},
            open_orders=[],
            observed_at_ms=now,
        ),
    )
    res_5c2 = runner.invoke(
        cli_mod.app,
        [
            "--stat-arb-state-json",
            str(sa_path),
            "--signal-source",
            "stat_arb",
            "--hwm-state",
            str(tmp_path / "hwm_5c2.json"),
            "--mm-audit-log",
            str(tmp_path / "mm.jsonl"),
            "--onchain-events-json",
            str(tmp_path / "onchain.json"),
        ],
    )
    assert res_5c2.exit_code == 0, res_5c2.output
    out_5c2 = json.loads(res_5c2.output)
    assert out_5c2["placed_count"] == 0
    assert out_5c2["sample_orders"] == []
    assert out_5c2["target_weights"]["THIN"] == pytest.approx(0.02, abs=1e-4)
    assert out_5c2["target_weights"]["BTC"] == pytest.approx(-0.02, abs=1e-4)

    # 2. 5C-5: THIN +$100 held, BTC=0, +0.035/-0.035 target -> THIN unwinds reduce_only, zero BTC sells
    sa_path.write_text(
        json.dumps(
            {
                "equity_usd": 100_000.0,
                "positions": {
                    "THIN/BTC": {
                        "coin_a": "THIN",
                        "coin_b": "BTC",
                        "sign_a": 1.0,
                        "notional_a_usd": 3_500.0,
                        "notional_b_usd": 3_500.0,
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        ex,
        "fetch_testnet_account",
        lambda _c, _a: ex.AccountSnapshot(
            equity_usd=10_000.0,
            free_margin_usd=9_500.0,
            positions_sz={"THIN": 10.0},
            position_notional_usd={"THIN": 100.0},
            open_orders=[],
            observed_at_ms=now,
        ),
    )
    res_5c5 = runner.invoke(
        cli_mod.app,
        [
            "--stat-arb-state-json",
            str(sa_path),
            "--signal-source",
            "stat_arb",
            "--hwm-state",
            str(tmp_path / "hwm_5c5.json"),
            "--mm-audit-log",
            str(tmp_path / "mm.jsonl"),
            "--onchain-events-json",
            str(tmp_path / "onchain.json"),
        ],
    )
    assert res_5c5.exit_code == 0, res_5c5.output
    out_5c5 = json.loads(res_5c5.output)
    assert out_5c5["target_weights"] == {}
    assert out_5c5["placed_count"] == 1
    assert out_5c5["sample_orders"][0]["coin"] == "THIN"
    assert out_5c5["sample_orders"][0]["side"] == "sell"
    assert out_5c5["sample_orders"][0]["reduce_only"] is True
    assert not any(o["coin"] == "BTC" for o in out_5c5["sample_orders"])

    # 3. Probe C: composite spot_perp ETH=-0.10 + THIN +$100 / BTC -$100 held -> ETH sell $1,000 executes, zero BTC orders
    sp_path.write_text(
        json.dumps(
            {
                "equity_usd": 100_000.0,
                "positions": {"ETH": {"base_symbol": "ETH", "direction": "forward", "perp_notional_usd": 10_000.0}},
            }
        ),
        encoding="utf-8",
    )
    sa_path.write_text(
        json.dumps(
            {
                "equity_usd": 100_000.0,
                "positions": {
                    "THIN/BTC": {
                        "coin_a": "THIN",
                        "coin_b": "BTC",
                        "sign_a": 1.0,
                        "notional_a_usd": 5_000.0,
                        "notional_b_usd": 5_000.0,
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        ex,
        "fetch_testnet_account",
        lambda _c, _a: ex.AccountSnapshot(
            equity_usd=10_000.0,
            free_margin_usd=9_500.0,
            positions_sz={"THIN": 10.0, "BTC": -0.001},
            position_notional_usd={"THIN": 100.0, "BTC": -100.0},
            open_orders=[],
            observed_at_ms=now,
        ),
    )
    res_pc = runner.invoke(
        cli_mod.app,
        [
            "--signal-source",
            "spot_perp+stat_arb",
            "--spot-perp-state-json",
            str(sp_path),
            "--stat-arb-state-json",
            str(sa_path),
            "--neutralize-net",
            "--hwm-state",
            str(tmp_path / "hwm_pc.json"),
            "--mm-audit-log",
            str(tmp_path / "mm.jsonl"),
            "--onchain-events-json",
            str(tmp_path / "onchain.json"),
        ],
    )
    assert res_pc.exit_code == 0, res_pc.output
    out_pc = json.loads(res_pc.output)
    assert out_pc["placed_count"] >= 1
    assert all(o["coin"] == "ETH" and o["side"] == "sell" and o["reduce_only"] is False for o in out_pc["sample_orders"])
    assert sum(float(o["notional_usd"]) for o in out_pc["sample_orders"]) == pytest.approx(1000.0, abs=5.0)
    assert not any(o["coin"] in {"BTC", "THIN"} for o in out_pc["sample_orders"])


def test_testnet_composite_unquoted_spot_perp_holding_does_not_skew_stat_arb_neutrality(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Challenger R3 Bug 2 (Probe 5E-2):
    In composite spot_perp+stat_arb, an unquoted held spot_perp coin (ETH=-0.15) reserves gross
    leverage without leaking into stat_arb's fixed_net_weight."""
    cli_mod = _load_script("scripts/analytics/run_hl_testnet_executor.py", "run_hl_testnet_executor_r4_b2")
    sp_path = tmp_path / "spot_perp.json"
    sa_path = tmp_path / "stat_arb.json"
    now = 1_796_000_000_000

    sp_path.write_text(
        json.dumps(
            {
                "equity_usd": 100_000.0,
                "positions": {"ETH": {"base_symbol": "ETH", "direction": "forward", "perp_notional_usd": 15_000.0}},
            }
        ),
        encoding="utf-8",
    )
    sa_path.write_text(
        json.dumps(
            {
                "equity_usd": 100_000.0,
                "positions": {
                    "SUI/AVAX": {
                        "coin_a": "SUI",
                        "coin_b": "AVAX",
                        "sign_a": 1.0,
                        "notional_a_usd": 5_000.0,
                        "notional_b_usd": 5_000.0,
                    }
                },
            }
        ),
        encoding="utf-8",
    )

    monkeypatch.setenv("HL_TESTNET_ACCOUNT_ADDRESS", "0x000000000000000000000000000000000000dEaD")
    monkeypatch.delenv("HL_TESTNET_ALLOW_COINS", raising=False)
    monkeypatch.delenv("HL_TESTNET_BLOCKED_COINS", raising=False)
    monkeypatch.delenv("HL_TESTNET_PRIVATE_KEY", raising=False)
    monkeypatch.setattr(cli_mod, "_load_dotenv", lambda _p: None)
    monkeypatch.setattr(cli_mod.time, "time", lambda: now / 1000.0)
    monkeypatch.setattr(cli_mod.pta, "fetch_all_user_ledger_updates", lambda _c, _a: [])
    monkeypatch.setattr(cli_mod.pta, "net_external_usdc_flow_usd", lambda _l, _a: 10_000.0)
    monkeypatch.setattr(
        ex,
        "fetch_testnet_account",
        lambda _c, _a: ex.AccountSnapshot(
            equity_usd=10_000.0,
            free_margin_usd=8_500.0,
            positions_sz={"ETH": -0.6},
            position_notional_usd={"ETH": -1_500.0},
            open_orders=[],
            observed_at_ms=now,
        ),
    )
    monkeypatch.setattr(
        ex,
        "fetch_testnet_meta",
        lambda _c: {
            "ETH": ex.AssetSpec("ETH", sz_decimals=4, max_leverage=25),
            "SUI": ex.AssetSpec("SUI", sz_decimals=1, max_leverage=10),
            "AVAX": ex.AssetSpec("AVAX", sz_decimals=2, max_leverage=10),
        },
    )
    monkeypatch.setattr(
        ex,
        "fetch_testnet_book_tops_and_depth",
        lambda _c, coins, open_orders=None: (
            {
                "ETH": (2_499.8, None, now),  # temporarily one-sided -> unquoted
                "SUI": (10.0, 10.005, now),
                "AVAX": (10.0, 10.005, now),
            },
            {
                "ETH": (50_000.0, 0.0),
                "SUI": (500_000.0, 500_000.0),
                "AVAX": (500_000.0, 500_000.0),
            },
        ),
    )
    ctxs = {
        "ETH": risk.AssetCtx(2_500.0, 2_500.0, 10.0, 1.0, 300_000_000.0, 80_000_000.0),
        "SUI": risk.AssetCtx(10.0, 10.0, 10.0, 1.0, 120_000_000.0, 35_000_000.0),
        "AVAX": risk.AssetCtx(10.0, 10.0, 10.0, 1.0, 110_000_000.0, 30_000_000.0),
    }
    monkeypatch.setattr(cli_mod.risk, "fetch_testnet_asset_ctxs", lambda _c: ctxs)
    monkeypatch.setattr(ex, "fetch_testnet_funding_apr", lambda _c: {})

    res = CliRunner().invoke(
        cli_mod.app,
        [
            "--signal-source",
            "spot_perp+stat_arb",
            "--spot-perp-state-json",
            str(sp_path),
            "--stat-arb-state-json",
            str(sa_path),
            "--neutralize-net",
            "--hwm-state",
            str(tmp_path / "hwm_5e2.json"),
            "--mm-audit-log",
            str(tmp_path / "mm.jsonl"),
            "--onchain-events-json",
            str(tmp_path / "onchain.json"),
        ],
    )
    assert res.exit_code == 0, res.output
    out = json.loads(res.output)
    assert out["target_weights"] == {"AVAX": pytest.approx(-0.05), "SUI": pytest.approx(0.05)}
    assert out["placed_count"] == 2
    by_coin = {o["coin"]: o for o in out["sample_orders"]}
    assert by_coin["SUI"]["side"] == "buy" and by_coin["SUI"]["reduce_only"] is False
    assert by_coin["AVAX"]["side"] == "sell" and by_coin["AVAX"]["reduce_only"] is False


def test_testnet_stat_arb_per_coin_sl_drops_paired_leg_no_naked_hedge(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Challenger R3 Bug 3 (Probe B + direct pair_groups unit tests):
    When one leg of a stat_arb pair triggers -1.5% NAV SL (or cooldown), the paired leg is dropped
    from eff_target_weights so unwinding the stopped leg never opens an unhedged opposing leg."""
    now = 1_796_000_000_000
    meta = {
        "THIN": ex.AssetSpec("THIN", sz_decimals=1, max_leverage=10),
        "BTC": ex.AssetSpec("BTC", sz_decimals=5, max_leverage=40),
    }
    bbo = {
        "THIN": (10.0, 10.005, now),
        "BTC": (99_990.0, 100_010.0, now),
    }
    limits = ex.RiskLimits(
        max_coin_unrealized_loss_pct_equity=1.5,
        coin_stop_loss_cooldown_hours=24.0,
        min_entry_top5_depth_usd=0.0,
    )

    # Direct unit test 1: THIN held +$500 with -$200 uPnL (-2.0% SL), BTC=0 -> THIN unwinds reduce_only, 0 BTC sells
    acct_unhedged = ex.AccountSnapshot(
        equity_usd=10_000.0,
        free_margin_usd=9_000.0,
        positions_sz={"THIN": 50.0},
        position_notional_usd={"THIN": 500.0},
        position_unrealized_pnl_usd={"THIN": -200.0},
        open_orders=[],
        observed_at_ms=now,
    )
    res_direct = ex.execute_rebalance_cycle(
        acct_unhedged,
        {"THIN": 0.05, "BTC": -0.05},
        meta,
        bbo,
        ex.DryRunAdapter(),
        limits=limits,
        now_ms=now,
        pair_groups=[{"THIN": 0.05, "BTC": -0.05}],
    )
    assert res_direct["coin_stop_loss_triggered"] == ["THIN"]
    assert res_direct["target_weights"] == {}
    assert len(res_direct["orders"]) == 1
    assert res_direct["orders"][0]["coin"] == "THIN"
    assert res_direct["orders"][0]["side"] == "sell"
    assert res_direct["orders"][0]["reduce_only"] is True

    # Direct unit test 2: Both THIN (+$500, SL) and BTC (-$500) held -> BOTH legs unwind reduce_only
    acct_both = ex.AccountSnapshot(
        equity_usd=10_000.0,
        free_margin_usd=9_000.0,
        positions_sz={"THIN": 50.0, "BTC": -0.005},
        position_notional_usd={"THIN": 500.0, "BTC": -500.0},
        position_unrealized_pnl_usd={"THIN": -200.0, "BTC": 50.0},
        open_orders=[],
        observed_at_ms=now,
    )
    res_both = ex.execute_rebalance_cycle(
        acct_both,
        {"THIN": 0.05, "BTC": -0.05},
        meta,
        bbo,
        ex.DryRunAdapter(),
        limits=limits,
        now_ms=now,
        pair_groups=[{"THIN": 0.05, "BTC": -0.05}],
    )
    assert res_both["target_weights"] == {}
    assert {o["coin"] for o in res_both["orders"]} == {"THIN", "BTC"}
    assert all(o["reduce_only"] is True for o in res_both["orders"])

    # Direct unit test 3: Composite spot_perp (BTC=-0.10) + stat_arb (THIN/BTC +0.05/-0.05), THIN hits SL ->
    # THIN unwinds reduce_only while spot_perp's BTC=-0.10 remains intact
    acct_comp = ex.AccountSnapshot(
        equity_usd=10_000.0,
        free_margin_usd=8_000.0,
        positions_sz={"THIN": 50.0, "BTC": -0.015},
        position_notional_usd={"THIN": 500.0, "BTC": -1_500.0},
        position_unrealized_pnl_usd={"THIN": -200.0, "BTC": 50.0},
        open_orders=[],
        observed_at_ms=now,
    )
    res_comp = ex.execute_rebalance_cycle(
        acct_comp,
        {"THIN": 0.05, "BTC": -0.15},
        meta,
        bbo,
        ex.DryRunAdapter(),
        limits=limits,
        now_ms=now,
        pair_groups=[{"THIN": 0.05, "BTC": -0.05}],
    )
    assert res_comp["target_weights"] == {"BTC": pytest.approx(-0.10)}
    by_c = {o["coin"]: o for o in res_comp["orders"]}
    assert by_c["THIN"]["side"] == "sell" and by_c["THIN"]["reduce_only"] is True
    assert by_c["BTC"]["side"] == "buy" and by_c["BTC"]["reduce_only"] is True
    assert by_c["BTC"]["sz"] == pytest.approx(0.005)

    # CLI Probe B end-to-end: THIN/BTC +0.05/-0.05, THIN +$500 with -$200 uPnL (-2.0% SL), BTC=0
    cli_mod = _load_script("scripts/analytics/run_hl_testnet_executor.py", "run_hl_testnet_executor_r4_b3")
    sa_path = tmp_path / "stat_arb.json"
    sa_path.write_text(
        json.dumps(
            {
                "equity_usd": 100_000.0,
                "positions": {
                    "THIN/BTC": {
                        "coin_a": "THIN",
                        "coin_b": "BTC",
                        "sign_a": 1.0,
                        "notional_a_usd": 5_000.0,
                        "notional_b_usd": 5_000.0,
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("HL_TESTNET_ACCOUNT_ADDRESS", "0x000000000000000000000000000000000000dEaD")
    monkeypatch.delenv("HL_TESTNET_ALLOW_COINS", raising=False)
    monkeypatch.delenv("HL_TESTNET_BLOCKED_COINS", raising=False)
    monkeypatch.delenv("HL_TESTNET_PRIVATE_KEY", raising=False)
    monkeypatch.setattr(cli_mod, "_load_dotenv", lambda _p: None)
    monkeypatch.setattr(cli_mod.time, "time", lambda: now / 1000.0)
    monkeypatch.setattr(cli_mod.pta, "fetch_all_user_ledger_updates", lambda _c, _a: [])
    monkeypatch.setattr(cli_mod.pta, "net_external_usdc_flow_usd", lambda _l, _a: 10_000.0)
    monkeypatch.setattr(ex, "fetch_testnet_account", lambda _c, _a: acct_unhedged)
    monkeypatch.setattr(ex, "fetch_testnet_meta", lambda _c: meta)
    monkeypatch.setattr(
        ex,
        "fetch_testnet_book_tops_and_depth",
        lambda _c, coins, open_orders=None: (
            {"THIN": (10.0, 10.005, now), "BTC": (99_990.0, 100_010.0, now)},
            {"THIN": (500_000.0, 500_000.0), "BTC": (500_000.0, 500_000.0)},
        ),
    )
    ctxs = {
        "BTC": risk.AssetCtx(100_000.0, 100_000.0, 10.0, 1.0, 500_000_000.0, 100_000_000.0),
        "THIN": risk.AssetCtx(10.0, 10.0, 10.0, 1.0, 100_000_000.0, 30_000_000.0),
    }
    monkeypatch.setattr(cli_mod.risk, "fetch_testnet_asset_ctxs", lambda _c: ctxs)
    monkeypatch.setattr(ex, "fetch_testnet_funding_apr", lambda _c: {})

    res_cli = CliRunner().invoke(
        cli_mod.app,
        [
            "--stat-arb-state-json",
            str(sa_path),
            "--signal-source",
            "stat_arb",
            "--hwm-state",
            str(tmp_path / "hwm_pb.json"),
            "--mm-audit-log",
            str(tmp_path / "mm.jsonl"),
            "--onchain-events-json",
            str(tmp_path / "onchain.json"),
        ],
    )
    assert res_cli.exit_code == 0, res_cli.output
    out_cli = json.loads(res_cli.output)
    assert out_cli["coin_stop_loss_triggered"] == ["THIN"]
    assert out_cli["target_weights"] == {}
    assert out_cli["placed_count"] == 1
    assert out_cli["sample_orders"][0]["coin"] == "THIN"
    assert out_cli["sample_orders"][0]["side"] == "sell"
    assert out_cli["sample_orders"][0]["reduce_only"] is True
    assert not any(o["coin"] == "BTC" for o in out_cli["sample_orders"])


# --------------------------------------------------------------------------- Iteration 5 Regression Tests (Reviewer R4 + Challenger R4)


def test_testnet_sl_pair_subtraction_preserves_opposite_sign_hedges_and_skips_absent_coins(
    tmp_path: Path,
) -> None:
    """Reviewer R4 Finding 1 (Case 1a, Case 1b) + Challenger R4 Bug 2 (ProbeB_e2) + read-only SL detector."""
    now = 1_796_000_000_000
    meta = {
        "THIN": ex.AssetSpec("THIN", sz_decimals=1, max_leverage=10),
        "SUI": ex.AssetSpec("SUI", sz_decimals=1, max_leverage=10),
        "BTC": ex.AssetSpec("BTC", sz_decimals=5, max_leverage=40),
    }
    bbo = {
        "THIN": (10.0, 10.005, now),
        "SUI": (10.0, 10.005, now),
        "BTC": (99_990.0, 100_010.0, now),
    }
    limits = ex.RiskLimits(
        max_coin_unrealized_loss_pct_equity=1.5,
        coin_stop_loss_cooldown_hours=24.0,
        min_entry_top5_depth_usd=0.0,
    )
    acct_thin_sl = ex.AccountSnapshot(
        equity_usd=10_000.0,
        free_margin_usd=9_000.0,
        positions_sz={"THIN": 50.0},
        position_notional_usd={"THIN": 500.0},
        position_unrealized_pnl_usd={"THIN": -200.0},
        open_orders=[],
        observed_at_ms=now,
    )

    # Read-only helper must detect SL without creating or mutating stop_loss_cooldowns_path
    cd_path = tmp_path / "sl_cooldowns.json"
    trig, cd_map, sl_set = ex.detect_coin_stop_loss_and_cooldowns(
        acct_thin_sl, limits, bbo=bbo, now_ms=now, stop_loss_cooldowns_path=cd_path
    )
    assert trig == ["THIN"]
    assert cd_map == {}
    assert sl_set == {"THIN"}
    assert not cd_path.exists()

    # Case 1a: Opposite-sign shared-coin pairs THIN/BTC (+0.05/-0.05) + SUI/BTC (-0.03/+0.03)
    res_1a = ex.execute_rebalance_cycle(
        acct_thin_sl,
        {"THIN": 0.05, "SUI": -0.03, "BTC": -0.02},
        meta,
        bbo,
        ex.DryRunAdapter(),
        limits=limits,
        now_ms=now,
        pair_groups=[{"THIN": 0.05, "BTC": -0.05}, {"SUI": -0.03, "BTC": 0.03}],
    )
    assert res_1a["target_weights"] == {"BTC": pytest.approx(0.03), "SUI": pytest.approx(-0.03)}
    by_c_1a = {o["coin"]: o for o in res_1a["orders"]}
    assert set(by_c_1a.keys()) == {"THIN", "SUI", "BTC"}
    assert by_c_1a["THIN"]["side"] == "sell" and by_c_1a["THIN"]["reduce_only"] is True
    assert by_c_1a["SUI"]["side"] == "sell" and by_c_1a["BTC"]["side"] == "buy"

    # Case 1b: Composite spot_perp Reverse Carry (BTC=+0.03) + THIN/BTC (+0.05/-0.05)
    res_1b = ex.execute_rebalance_cycle(
        acct_thin_sl,
        {"THIN": 0.05, "BTC": -0.02},
        meta,
        bbo,
        ex.DryRunAdapter(),
        limits=limits,
        now_ms=now,
        pair_groups=[{"THIN": 0.05, "BTC": -0.05}],
    )
    assert res_1b["target_weights"] == {"BTC": pytest.approx(0.03)}
    by_c_1b = {o["coin"]: o for o in res_1b["orders"]}
    assert by_c_1b["THIN"]["side"] == "sell" and by_c_1b["THIN"]["reduce_only"] is True
    assert by_c_1b["BTC"]["side"] == "buy" and by_c_1b["BTC"]["notional_usd"] == pytest.approx(300.0, abs=5.0)

    # ProbeB_e2: target_weights omits BTC (e.g. absent/filtered) -> must NOT insert BTC=+0.05
    res_e2 = ex.execute_rebalance_cycle(
        acct_thin_sl,
        {"THIN": 0.05},
        meta,
        bbo,
        ex.DryRunAdapter(),
        limits=limits,
        now_ms=now,
        pair_groups=[{"THIN": 0.05, "BTC": -0.05}],
    )
    assert res_e2["target_weights"] == {}
    assert len(res_e2["orders"]) == 1
    assert res_e2["orders"][0]["coin"] == "THIN"
    assert res_e2["orders"][0]["reduce_only"] is True


def test_testnet_multipair_sl_prefiltering_and_uniform_pair_scaling(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Challenger R4 Bug 1 (ProbeB_b2, ProbeB_b4, ProbeB_b3) + Reviewer R4 Finding 2 (Case 1c):
    SL/cooldown pairs drop BEFORE neutralization and _scale_sa_pairs_to_final preserves exact pair neutrality."""
    cli_mod = _load_script("scripts/analytics/run_hl_testnet_executor.py", "run_hl_testnet_executor_r5_sl")
    sa_path = tmp_path / "stat_arb.json"
    now = 1_796_000_000_000

    monkeypatch.setenv("HL_TESTNET_ACCOUNT_ADDRESS", "0x000000000000000000000000000000000000dEaD")
    monkeypatch.delenv("HL_TESTNET_ALLOW_COINS", raising=False)
    monkeypatch.delenv("HL_TESTNET_BLOCKED_COINS", raising=False)
    monkeypatch.delenv("HL_TESTNET_PRIVATE_KEY", raising=False)
    monkeypatch.setattr(cli_mod, "_load_dotenv", lambda _p: None)
    monkeypatch.setattr(cli_mod.time, "time", lambda: now / 1000.0)
    monkeypatch.setattr(cli_mod.pta, "fetch_all_user_ledger_updates", lambda _c, _a: [])
    monkeypatch.setattr(cli_mod.pta, "net_external_usdc_flow_usd", lambda _l, _a: 10_000.0)
    monkeypatch.setattr(
        ex,
        "fetch_testnet_meta",
        lambda _c: {
            "BTC": ex.AssetSpec("BTC", sz_decimals=5, max_leverage=40),
            "SUI": ex.AssetSpec("SUI", sz_decimals=1, max_leverage=10),
            "THIN": ex.AssetSpec("THIN", sz_decimals=1, max_leverage=10),
        },
    )
    monkeypatch.setattr(
        ex,
        "fetch_testnet_book_tops_and_depth",
        lambda _c, coins, open_orders=None: (
            {
                c: ((99_990.0, 100_010.0, now) if c == "BTC" else (10.0, 10.005, now))
                for c in coins
            },
            {c: (500_000.0, 500_000.0) for c in coins},
        ),
    )
    ctxs = {
        "BTC": risk.AssetCtx(100_000.0, 100_000.0, 10.0, 1.0, 500_000_000.0, 100_000_000.0),
        "SUI": risk.AssetCtx(10.0, 10.0, 10.0, 1.0, 120_000_000.0, 35_000_000.0),
        "THIN": risk.AssetCtx(10.0, 10.0, 10.0, 1.0, 120_000_000.0, 35_000_000.0),
    }
    monkeypatch.setattr(cli_mod.risk, "fetch_testnet_asset_ctxs", lambda _c: ctxs)
    monkeypatch.setattr(ex, "fetch_testnet_funding_apr", lambda _c: {})

    runner = CliRunner()

    # 1. ProbeB_b2 & b4: SUI/BTC (-0.10/+0.10) + THIN/BTC (+0.10/-0.10) where BTC nets 0.0, THIN hits SL
    sa_path.write_text(
        json.dumps(
            {
                "equity_usd": 100_000.0,
                "positions": {
                    "SUI/BTC": {
                        "coin_a": "SUI",
                        "coin_b": "BTC",
                        "sign_a": -1.0,
                        "notional_a_usd": 10_000.0,
                        "notional_b_usd": 10_000.0,
                    },
                    "THIN/BTC": {
                        "coin_a": "THIN",
                        "coin_b": "BTC",
                        "sign_a": 1.0,
                        "notional_a_usd": 10_000.0,
                        "notional_b_usd": 10_000.0,
                    },
                },
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        ex,
        "fetch_testnet_account",
        lambda _c, _a: ex.AccountSnapshot(
            equity_usd=10_000.0,
            free_margin_usd=9_000.0,
            positions_sz={"THIN": 50.0},
            position_notional_usd={"THIN": 500.0},
            position_unrealized_pnl_usd={"THIN": -200.0},
            open_orders=[],
            observed_at_ms=now,
        ),
    )
    for alt_cap in ("0.05", "0.025"):
        res_b2 = runner.invoke(
            cli_mod.app,
            [
                "--stat-arb-state-json",
                str(sa_path),
                "--signal-source",
                "stat_arb",
                "--max-alt-coin-weight",
                alt_cap,
                "--hwm-state",
                str(tmp_path / f"hwm_b2_{alt_cap}.json"),
                "--mm-audit-log",
                str(tmp_path / "mm.jsonl"),
                "--onchain-events-json",
                str(tmp_path / "onchain.json"),
            ],
        )
        assert res_b2.exit_code == 0, res_b2.output
        out_b2 = json.loads(res_b2.output)
        cap_f = float(alt_cap)
        assert out_b2["coin_stop_loss_triggered"] == ["THIN"]
        assert out_b2["target_weights"] == {"BTC": pytest.approx(cap_f), "SUI": pytest.approx(-cap_f)}
        by_c = {o["coin"]: o for o in out_b2["sample_orders"]}
        assert by_c["THIN"]["side"] == "sell" and by_c["THIN"]["reduce_only"] is True
        assert by_c["BTC"]["side"] == "buy" and by_c["BTC"]["notional_usd"] == pytest.approx(cap_f * 10_000.0, abs=5.0)
        assert by_c["SUI"]["side"] == "sell" and by_c["SUI"]["notional_usd"] == pytest.approx(cap_f * 10_000.0, abs=5.0)

    # 2. ProbeB_b3: SUI/BTC (+0.08/-0.08) + THIN/BTC (+0.02/-0.02), max_alt=0.05, THIN hits SL
    sa_path.write_text(
        json.dumps(
            {
                "equity_usd": 100_000.0,
                "positions": {
                    "SUI/BTC": {
                        "coin_a": "SUI",
                        "coin_b": "BTC",
                        "sign_a": 1.0,
                        "notional_a_usd": 8_000.0,
                        "notional_b_usd": 8_000.0,
                    },
                    "THIN/BTC": {
                        "coin_a": "THIN",
                        "coin_b": "BTC",
                        "sign_a": 1.0,
                        "notional_a_usd": 2_000.0,
                        "notional_b_usd": 2_000.0,
                    },
                },
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        ex,
        "fetch_testnet_account",
        lambda _c, _a: ex.AccountSnapshot(
            equity_usd=10_000.0,
            free_margin_usd=9_000.0,
            positions_sz={"THIN": 20.0},
            position_notional_usd={"THIN": 200.0},
            position_unrealized_pnl_usd={"THIN": -200.0},
            open_orders=[],
            observed_at_ms=now,
        ),
    )
    res_b3 = runner.invoke(
        cli_mod.app,
        [
            "--stat-arb-state-json",
            str(sa_path),
            "--signal-source",
            "stat_arb",
            "--allow-coins",
            "*",
            "--max-alt-coin-weight",
            "0.05",
            "--hwm-state",
            str(tmp_path / "hwm_b3.json"),
            "--mm-audit-log",
            str(tmp_path / "mm.jsonl"),
            "--onchain-events-json",
            str(tmp_path / "onchain.json"),
        ],
    )
    assert res_b3.exit_code == 0, res_b3.output
    out_b3 = json.loads(res_b3.output)
    assert out_b3["target_weights"] == {"BTC": pytest.approx(-0.05), "SUI": pytest.approx(0.05)}

    # 3. Verify _scale_sa_pairs_to_final passes dollar-neutral pair_groups when THIN is NOT in SL (e.g. cooldown later)
    captured_pairs: list[dict[str, float]] = []
    orig_exec = ex.execute_rebalance_cycle

    def _spy_exec(*args: Any, **kwargs: Any) -> dict[str, Any]:
        captured_pairs.clear()
        captured_pairs.extend(kwargs.get("pair_groups") or [])
        return orig_exec(*args, **kwargs)

    monkeypatch.setattr(ex, "execute_rebalance_cycle", _spy_exec)
    monkeypatch.setattr(
        ex,
        "fetch_testnet_account",
        lambda _c, _a: ex.AccountSnapshot(
            equity_usd=10_000.0,
            free_margin_usd=9_000.0,
            positions_sz={},
            open_orders=[],
            observed_at_ms=now,
        ),
    )
    sa_path.write_text(
        json.dumps(
            {
                "equity_usd": 100_000.0,
                "positions": {
                    "SUI/BTC": {
                        "coin_a": "SUI",
                        "coin_b": "BTC",
                        "sign_a": -1.0,
                        "notional_a_usd": 10_000.0,
                        "notional_b_usd": 10_000.0,
                    },
                    "THIN/BTC": {
                        "coin_a": "THIN",
                        "coin_b": "BTC",
                        "sign_a": 1.0,
                        "notional_a_usd": 10_000.0,
                        "notional_b_usd": 10_000.0,
                    },
                },
            }
        ),
        encoding="utf-8",
    )
    res_neut = runner.invoke(
        cli_mod.app,
        [
            "--stat-arb-state-json",
            str(sa_path),
            "--signal-source",
            "stat_arb",
            "--allow-coins",
            "*",
            "--max-alt-coin-weight",
            "0.03",
            "--hwm-state",
            str(tmp_path / "hwm_neut.json"),
            "--mm-audit-log",
            str(tmp_path / "mm.jsonl"),
            "--onchain-events-json",
            str(tmp_path / "onchain.json"),
        ],
    )
    assert res_neut.exit_code == 0, res_neut.output
    assert len(captured_pairs) == 2
    for pw in captured_pairs:
        assert sum(pw.values()) == pytest.approx(0.0, abs=1e-6)
        assert all(abs(v) == pytest.approx(0.03, abs=1e-6) for v in pw.values())


def test_testnet_held_unquoted_opposing_leg_with_sl_and_partial_outage_pairs(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Challenger R4 Bug 2 (ProbeB_d3) + Reviewer R4 Finding 3 (Case 1d partial vs systemic l2Book outage)."""
    cli_mod = _load_script("scripts/analytics/run_hl_testnet_executor.py", "run_hl_testnet_executor_r5_d3")
    sa_path = tmp_path / "stat_arb.json"
    now = 1_796_000_000_000
    sa_path.write_text(
        json.dumps(
            {
                "equity_usd": 100_000.0,
                "positions": {
                    "THIN/BTC": {
                        "coin_a": "THIN",
                        "coin_b": "BTC",
                        "sign_a": 1.0,
                        "notional_a_usd": 5_000.0,
                        "notional_b_usd": 5_000.0,
                    },
                    "SUI/AVAX": {
                        "coin_a": "SUI",
                        "coin_b": "AVAX",
                        "sign_a": 1.0,
                        "notional_a_usd": 5_000.0,
                        "notional_b_usd": 5_000.0,
                    },
                },
            }
        ),
        encoding="utf-8",
    )

    monkeypatch.setenv("HL_TESTNET_ACCOUNT_ADDRESS", "0x000000000000000000000000000000000000dEaD")
    monkeypatch.delenv("HL_TESTNET_ALLOW_COINS", raising=False)
    monkeypatch.delenv("HL_TESTNET_BLOCKED_COINS", raising=False)
    monkeypatch.delenv("HL_TESTNET_PRIVATE_KEY", raising=False)
    monkeypatch.setattr(cli_mod, "_load_dotenv", lambda _p: None)
    monkeypatch.setattr(cli_mod.time, "time", lambda: now / 1000.0)
    monkeypatch.setattr(cli_mod.pta, "fetch_all_user_ledger_updates", lambda _c, _a: [])
    monkeypatch.setattr(cli_mod.pta, "net_external_usdc_flow_usd", lambda _l, _a: 10_000.0)
    monkeypatch.setattr(
        ex,
        "fetch_testnet_meta",
        lambda _c: {
            "BTC": ex.AssetSpec("BTC", sz_decimals=5, max_leverage=40),
            "THIN": ex.AssetSpec("THIN", sz_decimals=1, max_leverage=10),
            "SUI": ex.AssetSpec("SUI", sz_decimals=1, max_leverage=10),
            "AVAX": ex.AssetSpec("AVAX", sz_decimals=2, max_leverage=10),
        },
    )
    ctxs = {
        "BTC": risk.AssetCtx(100_000.0, 100_000.0, 10.0, 1.0, 500_000_000.0, 100_000_000.0),
        "THIN": risk.AssetCtx(10.0, 10.0, 10.0, 1.0, 120_000_000.0, 35_000_000.0),
        "SUI": risk.AssetCtx(10.0, 10.0, 10.0, 1.0, 120_000_000.0, 35_000_000.0),
        "AVAX": risk.AssetCtx(10.0, 10.0, 10.0, 1.0, 120_000_000.0, 35_000_000.0),
    }
    monkeypatch.setattr(cli_mod.risk, "fetch_testnet_asset_ctxs", lambda _c: ctxs)
    monkeypatch.setattr(ex, "fetch_testnet_funding_apr", lambda _c: {})
    runner = CliRunner()

    # 1. ProbeB_d3: BTC held -$500 & one-sided unquoted, THIN held +$500 (-$200 SL, quoted) -> THIN unwinds reduce_only
    monkeypatch.setattr(
        ex,
        "fetch_testnet_account",
        lambda _c, _a: ex.AccountSnapshot(
            equity_usd=10_000.0,
            free_margin_usd=8_500.0,
            positions_sz={"THIN": 50.0, "BTC": -0.005},
            position_notional_usd={"THIN": 500.0, "BTC": -500.0},
            position_unrealized_pnl_usd={"THIN": -200.0, "BTC": 0.0},
            open_orders=[],
            observed_at_ms=now,
        ),
    )
    monkeypatch.setattr(
        ex,
        "fetch_testnet_book_tops_and_depth",
        lambda _c, coins, open_orders=None: (
            {
                "BTC": (99_990.0, None, now),
                "THIN": (10.0, 10.005, now),
                "SUI": (10.0, 10.005, now),
                "AVAX": (10.0, 10.005, now),
            },
            {
                "BTC": (500_000.0, 0.0),
                "THIN": (500_000.0, 500_000.0),
                "SUI": (500_000.0, 500_000.0),
                "AVAX": (500_000.0, 500_000.0),
            },
        ),
    )
    res_d3 = runner.invoke(
        cli_mod.app,
        [
            "--stat-arb-state-json",
            str(sa_path),
            "--signal-source",
            "stat_arb",
            "--hwm-state",
            str(tmp_path / "hwm_d3.json"),
            "--mm-audit-log",
            str(tmp_path / "mm.jsonl"),
            "--onchain-events-json",
            str(tmp_path / "onchain.json"),
        ],
    )
    assert res_d3.exit_code == 0, res_d3.output
    out_d3 = json.loads(res_d3.output)
    assert out_d3["coin_stop_loss_triggered"] == ["THIN"]
    assert not any(v.startswith("missing_quote") for v in out_d3.get("violations") or [])
    assert "BTC" not in out_d3["target_weights"]
    thin_orders = [o for o in out_d3["sample_orders"] if o["coin"] == "THIN"]
    assert len(thin_orders) == 1
    assert thin_orders[0]["side"] == "sell" and thin_orders[0]["reduce_only"] is True
    btc_orders = [o for o in out_d3["sample_orders"] if o["coin"] == "BTC"]
    assert len(btc_orders) == 1
    assert btc_orders[0]["side"] == "buy" and btc_orders[0]["reduce_only"] is True

    # 2. Case 1d (partial <= 35% l2Book outage: THIN observed_ms == 0 on 1 of 4 coins = 25%):
    #    THIN/BTC drops cleanly without opening naked BTC, while SUI/AVAX trades hedged.
    monkeypatch.setattr(
        ex,
        "fetch_testnet_account",
        lambda _c, _a: ex.AccountSnapshot(
            equity_usd=10_000.0,
            free_margin_usd=9_500.0,
            positions_sz={},
            open_orders=[],
            observed_at_ms=now,
        ),
    )
    monkeypatch.setattr(
        ex,
        "fetch_testnet_book_tops_and_depth",
        lambda _c, coins, open_orders=None: (
            {
                "BTC": (99_990.0, 100_010.0, now),
                "THIN": (None, None, 0),
                "SUI": (10.0, 10.005, now),
                "AVAX": (10.0, 10.005, now),
            },
            {
                "BTC": (500_000.0, 500_000.0),
                "THIN": (0.0, 0.0),
                "SUI": (500_000.0, 500_000.0),
                "AVAX": (500_000.0, 500_000.0),
            },
        ),
    )
    res_1d_partial = runner.invoke(
        cli_mod.app,
        [
            "--stat-arb-state-json",
            str(sa_path),
            "--signal-source",
            "stat_arb",
            "--hwm-state",
            str(tmp_path / "hwm_1d_p.json"),
            "--mm-audit-log",
            str(tmp_path / "mm.jsonl"),
            "--onchain-events-json",
            str(tmp_path / "onchain.json"),
        ],
    )
    assert res_1d_partial.exit_code == 0, res_1d_partial.output
    out_1d_p = json.loads(res_1d_partial.output)
    assert out_1d_p["status"] == "ok"
    assert out_1d_p["target_weights"] == {"AVAX": pytest.approx(-0.05), "SUI": pytest.approx(0.05)}
    assert {o["coin"] for o in out_1d_p["sample_orders"]} == {"SUI", "AVAX"}

    # 3. Systemic > 35% l2Book outage (THIN & SUI observed_ms == 0 -> 2/4 = 50%): still trips missing_quote
    monkeypatch.setattr(
        ex,
        "fetch_testnet_book_tops_and_depth",
        lambda _c, coins, open_orders=None: (
            {
                "BTC": (99_990.0, 100_010.0, now),
                "THIN": (None, None, 0),
                "SUI": (None, None, 0),
                "AVAX": (10.0, 10.005, now),
            },
            {
                "BTC": (500_000.0, 500_000.0),
                "THIN": (0.0, 0.0),
                "SUI": (0.0, 0.0),
                "AVAX": (500_000.0, 500_000.0),
            },
        ),
    )
    res_1d_sys = runner.invoke(
        cli_mod.app,
        [
            "--stat-arb-state-json",
            str(sa_path),
            "--signal-source",
            "stat_arb",
            "--hwm-state",
            str(tmp_path / "hwm_1d_s.json"),
            "--mm-audit-log",
            str(tmp_path / "mm.jsonl"),
            "--onchain-events-json",
            str(tmp_path / "onchain.json"),
        ],
    )
    assert res_1d_sys.exit_code == 0, res_1d_sys.output
    out_1d_s = json.loads(res_1d_sys.output)
    assert out_1d_s["status"] == "kill_switch_triggered"
    assert any(v.startswith("missing_quote:") for v in out_1d_s["violations"])
    assert out_1d_s["placed_count"] == 0


def test_f13_empty_telemetry_dicts_fail_closed_while_none_stays_disabled() -> None:
    now = 1_796_000_000_000
    bbo = {"ALT": (10.0, 10.01, now)}
    meta = {"ALT": ex.AssetSpec("ALT", sz_decimals=1, max_leverage=10)}
    limits_wl = ex.RiskLimits(
        min_entry_day_vol_usd=1_000_000.0,
        min_entry_oi_usd=500_000.0,
        min_entry_top5_depth_usd=10_000.0,
        min_entry_depth_order_mult=2.0,
    )

    # Non-None empty dict {} must fail closed in all three liquidity/risk gates
    assert "ALT" in ex.toxic_asset_blocked_coins(["ALT"], {}, limits_wl)
    assert "ALT" in ex.thin_book_blocked_coins(bbo, limits_wl, book_depth_usd={})
    assert "ALT" in ex.liquidity_whitelist_blocked_coins(
        ["ALT"], bbo, {}, limits_wl, book_depth_usd={"ALT": (20_000.0, 20_000.0)}
    )
    assert "ALT" in ex.liquidity_whitelist_blocked_coins(
        ["ALT"],
        bbo,
        {"ALT": {"day_ntl_vlm_usd": 5_000_000.0, "open_interest_usd": 5_000_000.0}},
        limits_wl,
        book_depth_usd={},
    )

    acct = ex.AccountSnapshot(
        equity_usd=10_000.0,
        free_margin_usd=9_500.0,
        positions_sz={},
        position_leverage={"ALT": ("cross", 3)},
        open_orders=[],
        observed_at_ms=now,
    )
    res_empty = ex.execute_rebalance_cycle(
        acct,
        {"ALT": 0.20},
        meta,
        bbo,
        ex.DryRunAdapter(),
        limits=limits_wl,
        now_ms=now,
        asset_ctxs={},
        book_depth_usd={},
    )
    assert res_empty["placed_count"] == 0
    assert "ALT" in res_empty["toxic_asset_blocked_coins"]
    assert "ALT" in res_empty["thin_book_blocked_coins"]

    # None preserves disabled/unprovided semantics for unit tests omitting book_depth_usd/asset_ctxs
    limits_no_vol = ex.RiskLimits(min_entry_top5_depth_usd=250.0, min_entry_day_vol_usd=0.0, min_entry_oi_usd=0.0)
    assert ex.thin_book_blocked_coins(bbo, limits_no_vol, book_depth_usd=None) == set()
    assert ex.toxic_asset_blocked_coins(["ALT"], None, limits_wl) == set()


def test_f13_and_f12_corrupt_state_json_fail_closed_and_missing_raises(tmp_path: Path) -> None:
    corrupt = tmp_path / "corrupt.json"
    corrupt.write_text("{truncated", encoding="utf-8")
    non_dict = tmp_path / "non_dict.json"
    non_dict.write_text("[1, 2, 3]", encoding="utf-8")
    nan_pos = tmp_path / "nan_pos.json"
    nan_pos.write_text(
        json.dumps(
            {
                "equity_usd": 100_000.0,
                "positions": {
                    "ETH/BTC": {"coin_a": "ETH", "coin_b": "BTC", "sign_a": "nan", "notional_a_usd": 5000.0}
                },
            }
        ),
        encoding="utf-8",
    )

    for p in (corrupt, non_dict):
        assert ex.stat_arb_state_to_pair_weights(p) == []
        assert ex.stat_arb_state_to_target_weights(p) == {}
        assert ex.spot_perp_state_to_target_weights(p) == {}
        assert ex.resolve_executor_target_weights(p, None, signal_source="metamodel") == {}
        assert ex.resolve_executor_target_weights(None, None, signal_source="stat_arb", stat_arb_state_json=p) == {}
        assert ex.resolve_executor_target_weights(None, None, signal_source="spot_perp", spot_perp_state_json=p) == {}

    assert ex.stat_arb_state_to_pair_weights(nan_pos) == []

    with pytest.raises(ValueError):
        ex.resolve_executor_target_weights(tmp_path / "missing.json", None, signal_source="metamodel")
    with pytest.raises(ValueError):
        ex.resolve_executor_target_weights(None, None, signal_source="spot_perp", spot_perp_state_json=None)

    # Paper stat-arb loader recovers cleanly on corrupt/non-dict state.json
    sa_dir = tmp_path / "sa_corrupt"
    sa_dir.mkdir(parents=True, exist_ok=True)
    (sa_dir / "state.json").write_text("{corrupt", encoding="utf-8")
    res_sa = sa.run_stat_arb_paper_tick(
        state_dir=sa_dir,
        cfg=sa.StatArbPaperConfig(),
        now_ms=1_796_000_000_000,
        candle_closes={},
        live_marks={},
    )
    assert res_sa["status"] == "ok"
    assert res_sa["state"]["equity_usd"] == pytest.approx(100_000.0)


def test_f11_f20_stat_arb_and_testnet_executor_reject_tkan_alpha_decayed_halt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from dataclasses import replace as dc_replace
    import hl_quant.hl_mm_avellaneda_stoikov as mm

    # 1. Testnet executor _passive_alo_limit_px returns None on tkan_alpha_decayed (even if post_only_safe forced True)
    spec = ex.AssetSpec("ETH", sz_decimals=3, max_leverage=25)
    orig_passive = mm.compute_passive_execution_quote

    def _decayed_passive(*args: Any, **kwargs: Any) -> Any:
        q = orig_passive(*args, **kwargs)
        return dc_replace(q, post_only_safe=True, halt_reason="tkan_alpha_decayed")

    monkeypatch.setattr(mm, "compute_passive_execution_quote", _decayed_passive)
    assert ex._passive_alo_limit_px("ETH", "buy", 2499.5, 2500.5, spec, notional_usd=500.0) is None

    # 2. Stat-Arb entry & voluntary TP exit enforce halt_reason is None alongside post_only_safe
    sa_dir = tmp_path / "sa_halt"
    sa_a, sa_b = _mean_reverting_pair(n=60, last_spread=-0.035, noise_sd=0.005, seed=123)
    cfg = sa.StatArbPaperConfig(
        entry_z=1.2,
        use_alo_maker=True,
        enable_cointegration_break_exit=False,
        enable_vol_jump_exit=False,
    )
    orig_pair_quotes = sa._quote_alo_pair_legs

    def _pair_halt(*args: Any, **kwargs: Any) -> Any:
        qa, qb, ea, eb = orig_pair_quotes(*args, **kwargs)
        return dc_replace(qa, post_only_safe=True, halt_reason="tkan_alpha_decayed"), qb, ea, eb

    monkeypatch.setattr(sa, "_quote_alo_pair_legs", _pair_halt)
    t0 = 1_796_000_000_000
    r_ent = sa.run_stat_arb_paper_tick(
        state_dir=sa_dir,
        cfg=cfg,
        now_ms=t0,
        pairs=(("ETH", "BTC"),),
        candle_closes={"ETH": sa_a, "BTC": sa_b},
        live_marks={"ETH": sa_a[-1], "BTC": sa_b[-1]},
        l2_books={
            "ETH": ([(sa_a[-1] * 0.9995, 50.0)], [(sa_a[-1] * 1.0005, 50.0)]),
            "BTC": ([(sa_b[-1] * 0.9995, 50.0)], [(sa_b[-1] * 1.0005, 50.0)]),
        },
    )
    assert r_ent["state"]["positions"] == {}
    assert sum(r_ent["state"]["gate_rejections"].values()) >= 1
    assert any(
        "tkan_alpha_decayed" in str(ev.get("detail", ""))
        for ev in (r_ent["state"].get("recent_gate_rejections") or [])
    )

    # Open cleanly first (restore mm.compute_passive_execution_quote), then halt on exit -> voluntary TP deferred until halt clears
    monkeypatch.setattr(mm, "compute_passive_execution_quote", orig_passive)
    monkeypatch.setattr(sa, "_quote_alo_pair_legs", orig_pair_quotes)
    sa_exit_dir = tmp_path / "sa_halt_exit"
    r_open = sa.run_stat_arb_paper_tick(
        state_dir=sa_exit_dir,
        cfg=cfg,
        now_ms=t0,
        pairs=(("ETH", "BTC"),),
        candle_closes={"ETH": sa_a, "BTC": sa_b},
        live_marks={"ETH": sa_a[-1], "BTC": sa_b[-1]},
        l2_books={
            "ETH": ([(sa_a[-1] * 0.9995, 50.0)], [(sa_a[-1] * 1.0005, 50.0)]),
            "BTC": ([(sa_b[-1] * 0.9995, 50.0)], [(sa_b[-1] * 1.0005, 50.0)]),
        },
    )
    assert "ETH/BTC" in r_open["state"]["positions"]

    monkeypatch.setattr(sa, "_quote_alo_pair_legs", _pair_halt)
    sa_rev = list(sa_a[:-1]) + [sa_b[-1] * 1.002]  # z crosses 0 cleanly
    r_exit_halted = sa.run_stat_arb_paper_tick(
        state_dir=sa_exit_dir,
        cfg=cfg,
        now_ms=t0 + 4 * 3_600_000,
        pairs=(("ETH", "BTC"),),
        candle_closes={"ETH": sa_rev, "BTC": sa_b},
        live_marks={"ETH": sa_rev[-1], "BTC": sa_b[-1]},
        l2_books={
            "ETH": ([(sa_rev[-1] * 0.9995, 50.0)], [(sa_rev[-1] * 1.0005, 50.0)]),
            "BTC": ([(sa_b[-1] * 0.9995, 50.0)], [(sa_b[-1] * 1.0005, 50.0)]),
        },
    )
    assert "ETH/BTC" in r_exit_halted["state"]["positions"]

    monkeypatch.setattr(sa, "_quote_alo_pair_legs", orig_pair_quotes)
    r_exit_clear = sa.run_stat_arb_paper_tick(
        state_dir=sa_exit_dir,
        cfg=cfg,
        now_ms=t0 + 8 * 3_600_000,
        pairs=(("ETH", "BTC"),),
        candle_closes={"ETH": sa_rev, "BTC": sa_b},
        live_marks={"ETH": sa_rev[-1], "BTC": sa_b[-1]},
        l2_books={
            "ETH": ([(sa_rev[-1] * 0.9995, 50.0)], [(sa_rev[-1] * 1.0005, 50.0)]),
            "BTC": ([(sa_b[-1] * 0.9995, 50.0)], [(sa_b[-1] * 1.0005, 50.0)]),
        },
    )
    assert "ETH/BTC" not in r_exit_clear["state"]["positions"]


def test_testnet_executor_passive_alo_and_plan_rebalance_fail_closed_on_invalid_bbo() -> None:
    spec_eth = ex.AssetSpec("ETH", sz_decimals=1, max_leverage=25)
    spec_btc = ex.AssetSpec("BTC", sz_decimals=3, max_leverage=25)
    invalid_bbos = [
        (float("nan"), 2500.0),
        (2500.0, float("nan")),
        (float("inf"), 2500.0),
        (2500.0, float("inf")),
        (-10.0, 2500.0),
        (2500.0, -10.0),
        (-10.0, -5.0),
        (0.0, 2500.0),
        (2500.0, 0.0),
        (0.0, 0.0),
        (2501.0, 2500.0),
        (2500.0001, 2500.0),
    ]

    for bid, ask in invalid_bbos:
        for side in ("buy", "sell"):
            for ref_px in (None, 2500.5):
                assert (
                    ex._passive_alo_limit_px(
                        "ETH",
                        side,
                        bid,
                        ask,
                        spec_eth,
                        notional_usd=5_000.0,
                        ref_px=ref_px,
                    )
                    is None
                )

        t0 = 1_796_000_000_000
        acct = ex.AccountSnapshot(
            equity_usd=10_000.0,
            free_margin_usd=10_000.0,
            positions_sz={},
            position_leverage={"ETH": ("cross", 3), "BTC": ("cross", 3)},
            open_orders=[],
            observed_at_ms=t0,
        )
        for refs in (None, {"ETH": 2500.5, "BTC": 80_000.0}):
            orders = ex.plan_rebalance_orders(
                acct,
                {"ETH": 0.25, "BTC": 0.25},
                {"ETH": spec_eth, "BTC": spec_btc},
                {"ETH": (bid, ask, t0), "BTC": (79_990.0, 80_010.0, t0)},
                ex.RiskLimits(),
                now_ms=t0,
                reference_px=refs,
            )
            assert [o for o in orders if o.coin == "ETH"] == []
            assert len([o for o in orders if o.coin == "BTC"]) >= 1


def test_stat_arb_and_testnet_executor_fail_closed_on_malformed_tob_and_books() -> None:
    cfg = sa.StatArbPaperConfig(use_alo_maker=True)
    malformed_books: list[object] = [
        "malformed",
        {"bids": [(2500.0, 100.0)], "asks": [(2501.0, 100.0)]},
        ([("bad", 100.0)], [(2500.0, 100.0)]),
        ([(None, 100.0)], [(2500.0, 100.0)]),
        ([100.0], [(2500.0, 100.0)]),
        ([(True, 100.0)], [(2500.0, 100.0)]),
        (123, [(2500.0, 100.0)]),
        ([], [(2500.0, 100.0)]),
        (None, [(2500.0, 100.0)]),
    ]
    for bad_bk in malformed_books:
        qa, qb, _ea, _eb = sa._quote_alo_pair_legs(
            "ETH",
            "BTC",
            "buy",
            "sell",
            2_000.0,
            2_000.0,
            marks={"ETH": 2500.5, "BTC": 80_000.0},
            hl_quotes={},
            l2_books={"ETH": bad_bk, "BTC": ([(79_990.0, 10.0)], [(80_010.0, 10.0)])},
            book_fetcher=None,
            http_client=None,
            live_marks_provided=True,
            info_url="https://api.hyperliquid.xyz/info",
            cfg=cfg,
            ts_ms=1_796_000_000_000,
            reduce_only=False,
            l2_cache={},
        )
        assert qa.post_only_safe is False
        assert qa.halt_reason is not None
        assert qa.sz == 0.0
        assert qb.post_only_safe is True

    for absent_bk in (None, ([], []), (None, None)):
        qa_fb, _qb, _ea, _eb = sa._quote_alo_pair_legs(
            "ETH",
            "BTC",
            "buy",
            "sell",
            2_000.0,
            2_000.0,
            marks={"ETH": 2500.5, "BTC": 80_000.0},
            hl_quotes={},
            l2_books={"ETH": absent_bk, "BTC": ([(79_990.0, 10.0)], [(80_010.0, 10.0)])},
            book_fetcher=None,
            http_client=None,
            live_marks_provided=True,
            info_url="https://api.hyperliquid.xyz/info",
            cfg=cfg,
            ts_ms=1_796_000_000_000,
            reduce_only=False,
            l2_cache={},
        )
        assert qa_fb.post_only_safe is True
        assert qa_fb.used_fallback is True
        assert qa_fb.fallback_reason == "mid_px_fallback_no_l2"

    spec_eth = ex.AssetSpec("ETH", sz_decimals=1, max_leverage=25)
    spec_btc = ex.AssetSpec("BTC", sz_decimals=3, max_leverage=25)
    t0 = 1_796_000_000_000
    acct = ex.AccountSnapshot(
        equity_usd=10_000.0,
        free_margin_usd=10_000.0,
        positions_sz={},
        position_leverage={"ETH": ("cross", 3), "BTC": ("cross", 3)},
        open_orders=[],
        observed_at_ms=t0,
    )
    for bad_bbo_pair in (("bad", 2500.0), (2500.0, "bad"), ("bad", None), (True, 2500.0), (False, False)):
        assert (
            ex._passive_alo_limit_px(
                "ETH",
                "buy",
                bad_bbo_pair[0],  # type: ignore[arg-type]
                bad_bbo_pair[1],  # type: ignore[arg-type]
                spec_eth,
                notional_usd=5_000.0,
                ref_px=2500.5,
            )
            is None
        )
        orders = ex.plan_rebalance_orders(
            acct,
            {"ETH": 0.25, "BTC": 0.25},
            {"ETH": spec_eth, "BTC": spec_btc},
            {"ETH": (bad_bbo_pair[0], bad_bbo_pair[1], t0), "BTC": (79_990.0, 80_010.0, t0)},  # type: ignore[dict-item]
            ex.RiskLimits(),
            now_ms=t0,
            reference_px={"ETH": 2500.5, "BTC": 80_000.0},
        )
        assert [o for o in orders if o.coin == "ETH"] == []
        assert len([o for o in orders if o.coin == "BTC"]) >= 1

    # Malformed non-3-tuple bbo entry for ETH also skips cleanly without dropping BTC
    orders_bad_entry = ex.plan_rebalance_orders(
        acct,
        {"ETH": 0.25, "BTC": 0.25},
        {"ETH": spec_eth, "BTC": spec_btc},
        {"ETH": "malformed", "BTC": (79_990.0, 80_010.0, t0)},  # type: ignore[dict-item]
        ex.RiskLimits(),
        now_ms=t0,
    )
    assert [o for o in orders_bad_entry if o.coin == "ETH"] == []
    assert len([o for o in orders_bad_entry if o.coin == "BTC"]) >= 1


def test_tier5_hyperevm_rpc_rejects_embedded_userinfo_credentials() -> None:
    for bad_url in (
        "https://user:secret@rpc.hyperevm.example/v1",
        "http://token@127.0.0.1:8545",
    ):
        with pytest.raises(ValueError, match="userinfo"):
            evm._validate_rpc_url(bad_url)


def test_tier5_detect_coin_stop_loss_handles_nan_unrealized_pnl(caplog: pytest.LogCaptureFixture) -> None:
    acct = ex.AccountSnapshot(
        equity_usd=10_000.0,
        free_margin_usd=9_000.0,
        positions_sz={"ETH": 1.0},
        position_entry_px={"ETH": 2500.0},
        position_unrealized_pnl_usd={"ETH": float("nan")},
        open_orders=[],
        observed_at_ms=1_796_000_000_000,
    )
    caplog.clear()
    trig, _, sl_set = ex.detect_coin_stop_loss_and_cooldowns(
        acct,
        ex.RiskLimits(max_coin_unrealized_loss_pct_equity=1.5),
    )
    assert trig == ["ETH"]
    assert sl_set == {"ETH"}
    assert "non-finite unrealizedPnl" in caplog.text

    # When finite mark fallback exists and position is in profit, fallback mark governs cleanly
    trig_ok, _, sl_ok = ex.detect_coin_stop_loss_and_cooldowns(
        acct,
        ex.RiskLimits(max_coin_unrealized_loss_pct_equity=1.5),
        reference_px={"ETH": 2550.0},
    )
    assert trig_ok == []
    assert sl_ok == set()
    assert sa._f(np.bool_(True), -1.0) == -1.0


def test_r2_stat_arb_state_drops_single_leg_and_same_coin_pairs(tmp_path: Path) -> None:
    """R2-1: Stat-Arb pairs with missing/NaN/<=0 leg or coin_a == coin_b are dropped completely."""
    sa_path = tmp_path / "stat_arb_corrupt_legs.json"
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
                    "HYPE/ZERO": {
                        "coin_a": "HYPE",
                        "coin_b": "ARB",
                        "sign_a": 1.0,
                        "notional_a_usd": 1_000.0,
                        "notional_b_usd": 0.0,
                    },
                    "MISSING_COIN": {
                        "coin_a": "",
                        "coin_b": "DOGE",
                        "sign_a": 1.0,
                        "notional_a_usd": 1_000.0,
                        "notional_b_usd": 1_000.0,
                    },
                    "SAME/SAME": {
                        "coin_a": "OP",
                        "coin_b": "OP",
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

    pair_ws = ex.stat_arb_state_to_pair_weights(sa_path)
    assert pair_ws == [{"SOL": pytest.approx(0.1), "AVAX": pytest.approx(-0.1)}]

    target_ws = ex.stat_arb_state_to_target_weights(sa_path)
    assert target_ws == {"SOL": pytest.approx(0.1), "AVAX": pytest.approx(-0.1)}

    neutral = ex.neutralize_target_weights(target_ws, max_gross=0.8)
    assert neutral == {"SOL": pytest.approx(0.1), "AVAX": pytest.approx(-0.1)}


def test_pr93_review_stat_arb_treasury_yield_uses_opening_balance(tmp_path: Path) -> None:
    """PR #93 review fix: Stat-Arb lending yield accrues on opening prev_swept, not post-trade closing sweep."""
    t0 = 1_796_000_000_000
    t1 = t0 + 24 * 3_600_000
    cfg = sa.StatArbPaperConfig(
        starting_capital_usd=50_000.0,
        slot_notional_usd=10_000.0,
        per_leg_leverage=2.0,
        entry_z=1.5,
        enable_treasury_auto_sweep=True,
        idle_cash_lending_apr_pct=5.5,
        use_alo_maker=False,
    )
    calm_a = [2500.0 + (2.0 if i % 2 == 0 else -2.0) for i in range(60)]
    calm_b = [80_000.0 for _ in range(60)]
    r0 = sa.run_stat_arb_paper_tick(
        state_dir=tmp_path,
        cfg=cfg,
        now_ms=t0,
        pairs=(("ETH", "BTC"),),
        candle_closes={"ETH": calm_a, "BTC": calm_b},
        live_marks={"ETH": calm_a[-1], "BTC": calm_b[-1]},
    )
    assert r0["state"]["swept_treasury_usd"] == pytest.approx(50_000.0)

    # Next tick 24h later opens a position (locking $10,000 margin + buffer), but yield must accrue on $50,000 opening balance
    open_a = list(calm_a)
    open_a[-1] = 2580.0
    r1 = sa.run_stat_arb_paper_tick(
        state_dir=tmp_path,
        cfg=cfg,
        now_ms=t1,
        pairs=(("ETH", "BTC"),),
        candle_closes={"ETH": open_a, "BTC": calm_b},
        live_marks={"ETH": 2580.0, "BTC": 80_000.0},
    )
    expected_24h = 50_000.0 * (0.055 / 365.0)
    assert len(r1["state"]["positions"]) == 1
    assert r1["state"]["cum_idle_yield_usd"] == pytest.approx(expected_24h, abs=0.05)











