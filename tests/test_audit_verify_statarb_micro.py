from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

from typer.testing import CliRunner

from hl_quant import hl_micro_alpha_paper as ma
from hl_quant import hl_stat_arb_paper as sa


def _ts_utc(year: int, month: int, day: int, hour: int, minute: int = 0, second: int = 0) -> int:
    return int(datetime(year, month, day, hour, minute, second, tzinfo=timezone.utc).timestamp() * 1000)


def _stationary_oscillation(base: float, amp: float, n: int) -> list[float]:
    return [base * (1.0 + (amp if i % 2 == 0 else -amp)) for i in range(n)]


def test_statarb_realistic_alo_slippage_default_off(tmp_path: Path) -> None:
    """Default enable_realistic_alo_slippage=False preserves 0.5 bps/leg/side floor and zero L2 slippage."""
    t0 = _ts_utc(2026, 12, 3, 10, 0, 0)
    eth_hist = _stationary_oscillation(3000.0, 0.004, 58) + [3000.0 * 0.985, 3000.0 * 0.987]
    btc_hist = [90_000.0 for _ in range(60)]
    # Wide 2 bps spread so effective_cost_bps = max(min_alo_cost_bps, 1.5 - 1.0) = 0.5 bps
    books = {
        "ETH": ([(eth_hist[-1] * 0.9999, 50_000.0)], [(eth_hist[-1] * 1.0001, 50_000.0)]),
        "BTC": ([(90_000.0 * 0.9999, 50_000.0)], [(90_000.0 * 1.0001, 50_000.0)]),
    }
    cfg = sa.StatArbPaperConfig(
        slot_notional_usd=10_000.0,
        entry_z=1.5,
        exit_z=0.10,
        stop_z=4.0,
        enable_stationarity_filter=False,
        enable_breakout_divergence_filter=False,
        require_z_hook_confirmation=False,
        min_tp_cost_mult=0.0,
        enable_vol_scaled_sizing=False,
        enable_cointegration_break_exit=False,
        enable_vol_jump_exit=False,
    )
    assert cfg.enable_realistic_alo_slippage is False
    assert cfg.realistic_hl_min_alo_cost_bps == 1.0

    r0 = sa.run_stat_arb_paper_tick(
        None,
        state_dir=tmp_path / "sa_default",
        cfg=cfg,
        now_ms=t0,
        pairs=(("ETH", "BTC"),),
        candle_closes={"ETH": eth_hist, "BTC": btc_hist},
        live_marks={"ETH": eth_hist[-1], "BTC": 90_000.0},
        l2_books=books,
    )
    open_trades = [t for t in r0["trades_this_tick"] if t["action"] == "OPEN"]
    assert len(open_trades) == 1
    # 2 legs * $10,000 * 0.5 bps = $1.00
    assert open_trades[0]["cost_usd"] == 1.0
    assert open_trades[0]["slippage_usd"] == 0.0
    assert r0["state"]["cum_slippage_usd"] == 0.0


def test_statarb_realistic_alo_slippage_hl_floor_and_hip3_exempt() -> None:
    """enable_realistic_alo_slippage=True enforces 1.0 bps/leg/side (4.0 bps RT) for HL, 0.30 bps for HIP-3 Growth."""
    cfg = sa.StatArbPaperConfig(
        enable_realistic_alo_slippage=True,
        realistic_hl_min_alo_cost_bps=1.0,
        enable_hip3_growth_pairs=True,
    )
    marks = {"ETH": 3000.0, "BTC": 90_000.0, "xyz:NVDA": 140.0, "xyz:AMD": 150.0}
    books = {
        "ETH": ([(2999.7, 50_000.0)], [(3000.3, 50_000.0)]),
        "BTC": ([(89991.0, 50_000.0)], [(90009.0, 50_000.0)]),
        "xyz:NVDA": ([(139.986, 50_000.0)], [(140.014, 50_000.0)]),
        "xyz:AMD": ([(149.985, 50_000.0)], [(150.015, 50_000.0)]),
    }
    _qa, _qb, eff_eth, eff_btc = sa._quote_alo_pair_legs(
        "ETH",
        "BTC",
        "buy",
        "sell",
        10_000.0,
        10_000.0,
        marks=marks,
        hl_quotes={},
        l2_books=books,
        book_fetcher=None,
        http_client=None,
        live_marks_provided=True,
        info_url="",
        cfg=cfg,
        ts_ms=_ts_utc(2026, 12, 3, 10, 0, 0),
        reduce_only=False,
        l2_cache={},
    )
    assert eff_eth >= 1.0
    assert eff_btc >= 1.0
    # 4 leg-sides * 1.0 bps = 4.0 bps RT base
    assert 2.0 * (eff_eth + eff_btc) >= 4.0

    _qn, _qamd, eff_nvda, eff_amd = sa._quote_alo_pair_legs(
        "xyz:NVDA",
        "xyz:AMD",
        "buy",
        "sell",
        10_000.0,
        10_000.0,
        marks=marks,
        hl_quotes={},
        l2_books=books,
        book_fetcher=None,
        http_client=None,
        live_marks_provided=True,
        info_url="",
        cfg=cfg,
        ts_ms=_ts_utc(2026, 12, 3, 10, 0, 0),
        reduce_only=False,
        l2_cache={},
    )
    # HIP-3 Growth Mode stays at 0.30 bps/leg/side (1.20 bps RT)
    assert abs(eff_nvda - 0.30) < 1e-6
    assert abs(eff_amd - 0.30) < 1e-6


def test_statarb_realistic_alo_l2_book_slippage_recorded(tmp_path: Path) -> None:
    """Thin L2 book produces positive slippage_usd on trades and accumulates state['cum_slippage_usd']."""
    t0 = _ts_utc(2026, 12, 3, 10, 0, 0)
    eth_hist = _stationary_oscillation(3000.0, 0.004, 58) + [3000.0 * 0.985, 3000.0 * 0.987]
    btc_hist = [90_000.0 for _ in range(60)]
    eth_px = eth_hist[-1]
    # Thin ETH book: only $1,000 at BBO, remaining $9,000 at +10 bps worse price
    books = {
        "ETH": (
            [(eth_px * 0.9999, 1000.0 / eth_px), (eth_px * 0.9989, 50.0)],
            [(eth_px * 1.0001, 1000.0 / eth_px), (eth_px * 1.0011, 50.0)],
        ),
        "BTC": (
            [(90_000.0 * 0.9999, 10.0)],
            [(90_000.0 * 1.0001, 10.0)],
        ),
    }
    cfg = sa.StatArbPaperConfig(
        slot_notional_usd=10_000.0,
        entry_z=1.5,
        exit_z=0.10,
        stop_z=4.0,
        enable_stationarity_filter=False,
        enable_breakout_divergence_filter=False,
        require_z_hook_confirmation=False,
        min_tp_cost_mult=0.0,
        enable_vol_scaled_sizing=False,
        enable_cointegration_break_exit=False,
        enable_vol_jump_exit=False,
        enable_realistic_alo_slippage=True,
        realistic_hl_min_alo_cost_bps=1.0,
    )
    state_dir = tmp_path / "sa_l2_slip"
    r0 = sa.run_stat_arb_paper_tick(
        None,
        state_dir=state_dir,
        cfg=cfg,
        now_ms=t0,
        pairs=(("ETH", "BTC"),),
        candle_closes={"ETH": eth_hist, "BTC": btc_hist},
        live_marks={"ETH": eth_px, "BTC": 90_000.0},
        l2_books=books,
    )
    open_trades = [t for t in r0["trades_this_tick"] if t["action"] == "OPEN"]
    assert len(open_trades) == 1
    assert open_trades[0]["slippage_usd"] > 0.0
    assert r0["state"]["cum_slippage_usd"] == open_trades[0]["slippage_usd"]
    # Base ALO floor ($2.00 for 2 legs * 1.0 bps) + L2 slippage
    assert open_trades[0]["cost_usd"] > 2.0

    # Tick 1 (+1h): mean reversion to exit_z -> CLOSE also records slippage_usd and updates cum_slippage_usd
    t1 = t0 + 3_600_000
    eth_t1 = eth_hist + [3000.0]
    btc_t1 = btc_hist + [90_000.0]
    books_t1 = {
        "ETH": (
            [(3000.0 * 0.9999, 1000.0 / 3000.0), (3000.0 * 0.9989, 50.0)],
            [(3000.0 * 1.0001, 1000.0 / 3000.0), (3000.0 * 1.0011, 50.0)],
        ),
        "BTC": (
            [(90_000.0 * 0.9999, 10.0)],
            [(90_000.0 * 1.0001, 10.0)],
        ),
    }
    r1 = sa.run_stat_arb_paper_tick(
        None,
        state_dir=state_dir,
        cfg=cfg,
        now_ms=t1,
        pairs=(("ETH", "BTC"),),
        candle_closes={"ETH": eth_t1[-60:], "BTC": btc_t1[-60:]},
        live_marks={"ETH": 3000.0, "BTC": 90_000.0},
        l2_books=books_t1,
    )
    close_trades = [t for t in r1["trades_this_tick"] if t["action"] == "CLOSE"]
    assert len(close_trades) == 1
    assert close_trades[0]["slippage_usd"] > 0.0
    assert r1["state"]["cum_slippage_usd"] > r0["state"]["cum_slippage_usd"]


def test_statarb_cli_has_realistic_alo_slippage_flag(tmp_path: Path) -> None:
    """run_hl_stat_arb_paper_tick.py exposes --enable-realistic-alo-slippage."""
    import scripts.analytics.run_hl_stat_arb_paper_tick as cli_mod

    import re

    runner = CliRunner()
    res_help = runner.invoke(cli_mod.app, ["--help"], env={"COLUMNS": "200", "NO_COLOR": "1", "TERM": "dumb"})
    assert res_help.exit_code == 0
    clean_help = re.sub(r"\x1b\[[0-9;]*m", "", res_help.output)
    assert "--enable-realistic-alo-slippage" in clean_help

    with patch.object(cli_mod.sa, "run_stat_arb_paper_tick", return_value={"status": "ok", "state": {"equity_usd": 100000.0, "positions": {}}, "trades_this_tick": []}) as mock_tick:
        res = runner.invoke(
            cli_mod.app,
            ["--state-dir", str(tmp_path / "sa_cli"), "--enable-realistic-alo-slippage"],
        )
        assert res.exit_code == 0, res.output
        assert mock_tick.call_args.kwargs["cfg"].enable_realistic_alo_slippage is True


def test_micro_alpha_losing_coin_cooldown_blocks_and_expires(tmp_path: Path) -> None:
    """Losing :00 settlement close sets coin_loss_cooldown_until_ms and blocks re-entry until expiry."""
    state_dir = tmp_path / "ma_cooldown"
    cfg = ma.MicroAlphaPaperConfig(
        settlement_min_oi_usd=10_000_000.0,
        settlement_min_capture_5m_bps=5.0,
        settlement_min_abs_apr_pct=0.0,
        settlement_beta_hedge=False,
        losing_coin_cooldown_hours=4.0,
        min_tick_interval_ms=60_000,
    )
    micro_rows = [
        {
            "coin": "DOGE",
            "mark_px": 0.20,
            "open_interest_usd": 50_000_000.0,
            "funding_hourly_bps": 10.0,
            "receiver_side": "short",
            "net_capture_1m_bps": 8.0,
            "net_capture_5m_bps": 12.0,
            "residual_vol_18m_bps": 25.0,
        }
    ]

    # 1. Open at 10:56:00 UTC
    t_open = _ts_utc(2026, 12, 3, 10, 56, 0)
    r_open = ma.run_micro_alpha_paper_tick(
        state_dir=state_dir,
        cfg=cfg,
        now_ms=t_open,
        live_marks={"DOGE": 0.20},
        live_funding_hourly_bps={"DOGE": 10.0},
        live_funding_micro_rows=micro_rows,
        live_oi_usd={"DOGE": 50_000_000.0},
    )
    assert "DOGE" in r_open["state"]["settlement_positions"]

    # 2. Close at 11:15:00 UTC with adverse price move (short DOGE loses as price jumps +5%)
    t_close = _ts_utc(2026, 12, 3, 11, 15, 0)
    r_close = ma.run_micro_alpha_paper_tick(
        state_dir=state_dir,
        cfg=cfg,
        now_ms=t_close,
        live_marks={"DOGE": 0.21},
        live_funding_hourly_bps={"DOGE": 10.0},
        settled_funding_hourly_bps={"DOGE": 10.0},
        live_funding_micro_rows=micro_rows,
        live_oi_usd={"DOGE": 50_000_000.0},
    )
    assert "DOGE" not in r_close["state"]["settlement_positions"]
    close_trades = [t for t in r_close["trades"] if t["action"] == "SETTLEMENT_CLOSE"]
    assert len(close_trades) == 1
    assert close_trades[0]["final_net_pnl_usd"] < 0.0
    expected_until = t_close + int(4.0 * 3_600_000)
    assert r_close["state"]["coin_loss_cooldown_until_ms"]["DOGE"] == expected_until

    # 3. Try to re-enter at 11:56:00 UTC (inside 4h cooldown) -> rejected with coin_loss_cooldown
    t_reentry_blocked = _ts_utc(2026, 12, 3, 11, 56, 0)
    r_blocked = ma.run_micro_alpha_paper_tick(
        state_dir=state_dir,
        cfg=cfg,
        now_ms=t_reentry_blocked,
        live_marks={"DOGE": 0.20},
        live_funding_hourly_bps={"DOGE": 10.0},
        live_funding_micro_rows=micro_rows,
        live_oi_usd={"DOGE": 50_000_000.0},
    )
    assert "DOGE" not in r_blocked["state"]["settlement_positions"]
    assert r_blocked["state"]["gate_rejections"].get("cooldown", 0) >= 1
    assert any(
        ev.get("symbol") == "DOGE" and ev.get("reason_raw") == "coin_loss_cooldown"
        for ev in r_blocked["state"].get("recent_gate_rejections", [])
    )

    # 4. Try to re-enter at 15:56:00 UTC (> 4h after 11:15:00) -> allowed!
    t_reentry_ok = _ts_utc(2026, 12, 3, 15, 56, 0)
    r_ok = ma.run_micro_alpha_paper_tick(
        state_dir=state_dir,
        cfg=cfg,
        now_ms=t_reentry_ok,
        live_marks={"DOGE": 0.20},
        live_funding_hourly_bps={"DOGE": 10.0},
        live_funding_micro_rows=micro_rows,
        live_oi_usd={"DOGE": 50_000_000.0},
    )
    assert "DOGE" in r_ok["state"]["settlement_positions"]
    assert "DOGE" not in r_ok["state"]["coin_loss_cooldown_until_ms"]


def test_micro_alpha_winning_coin_no_cooldown(tmp_path: Path) -> None:
    """Winning :00 settlement close does not trigger coin_loss_cooldown."""
    state_dir = tmp_path / "ma_win"
    cfg = ma.MicroAlphaPaperConfig(
        settlement_min_oi_usd=10_000_000.0,
        settlement_min_capture_5m_bps=5.0,
        settlement_min_abs_apr_pct=0.0,
        settlement_beta_hedge=False,
        losing_coin_cooldown_hours=4.0,
        min_tick_interval_ms=60_000,
    )
    micro_rows = [
        {
            "coin": "SOL",
            "mark_px": 200.0,
            "open_interest_usd": 50_000_000.0,
            "funding_hourly_bps": 12.0,
            "receiver_side": "short",
            "net_capture_1m_bps": 8.0,
            "net_capture_5m_bps": 12.0,
            "residual_vol_18m_bps": 25.0,
        }
    ]
    t_open = _ts_utc(2026, 12, 3, 10, 56, 0)
    ma.run_micro_alpha_paper_tick(
        state_dir=state_dir,
        cfg=cfg,
        now_ms=t_open,
        live_marks={"SOL": 200.0},
        live_funding_hourly_bps={"SOL": 12.0},
        live_funding_micro_rows=micro_rows,
        live_oi_usd={"SOL": 50_000_000.0},
    )
    t_close = _ts_utc(2026, 12, 3, 11, 15, 0)
    r_close = ma.run_micro_alpha_paper_tick(
        state_dir=state_dir,
        cfg=cfg,
        now_ms=t_close,
        live_marks={"SOL": 199.5},
        live_funding_hourly_bps={"SOL": 12.0},
        settled_funding_hourly_bps={"SOL": 12.0},
        live_funding_micro_rows=micro_rows,
        live_oi_usd={"SOL": 50_000_000.0},
    )
    close_trades = [t for t in r_close["trades"] if t["action"] == "SETTLEMENT_CLOSE"]
    assert len(close_trades) == 1
    assert close_trades[0]["final_net_pnl_usd"] > 0.0
    assert r_close["state"]["coin_loss_cooldown_until_ms"] == {}


def test_micro_alpha_cli_has_losing_coin_cooldown_flag() -> None:
    """run_hl_micro_alpha_paper_tick.py exposes --losing-coin-cooldown-hours defaulting to 4.0."""
    import scripts.analytics.run_hl_micro_alpha_paper_tick as cli_mod

    import re

    runner = CliRunner()
    res_help = runner.invoke(cli_mod.app, ["--help"], env={"COLUMNS": "200", "NO_COLOR": "1", "TERM": "dumb"})
    assert res_help.exit_code == 0
    clean_help = re.sub(r"\x1b\[[0-9;]*m", "", res_help.output)
    assert "--losing-coin-cooldown-hours" in clean_help
