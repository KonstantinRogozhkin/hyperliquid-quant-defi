"""Smoke tests verifying E2E test infrastructure & synthetic factories against baseline `7d3b68a`."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

import numpy as np
import pytest

from hl_quant import hl_autopilot as ap
from hl_quant import hl_boros_paper as bp
from hl_quant import hl_cex_dex_paper as cdp
from hl_quant import hl_circuit_breaker as cb
from hl_quant import hl_cross_dex_paper as xdp
from hl_quant import hl_hip3_paper as h3p
from hl_quant import hl_hyperevm_defi as evm
from hl_quant import hl_lob_tkan as tkan
from hl_quant import hl_mm_avellaneda_stoikov as mm_as
from hl_quant import hl_spot_perp_arb as spa
from hl_quant import hl_stat_arb_paper as sa
from hl_quant import hl_testnet_executor as te
from tests.e2e_yield import conftest as e2e_conftest
from tests.e2e_yield import helpers as h


def _snapshot_repo_data_tree(repo_root: Path) -> dict[Path, int]:
    data_dir = repo_root / "data"
    if not data_dir.exists():
        return {}
    return {p: p.stat().st_mtime_ns for p in data_dir.rglob("*") if p.is_file()}


def test_isolated_data_root_and_sleeve_dirs(
    e2e_data_root: Path,
    e2e_sleeve_dirs: dict[str, Path],
    e2e_base_now_ms: int,
) -> None:
    repo_data = h.REPO_WORKTREE_ROOT / "data"
    assert repo_data not in e2e_data_root.parents
    assert e2e_data_root != repo_data
    for name in e2e_conftest.SLEEVE_DIR_NAMES:
        assert name in e2e_sleeve_dirs
        assert e2e_sleeve_dirs[name].is_dir()
        assert e2e_sleeve_dirs[name].parent == e2e_data_root
    dt = datetime.fromtimestamp(e2e_base_now_ms / 1000.0, tz=timezone.utc)
    assert dt.minute == 15
    assert dt.second == 0


def test_config_inspection_helpers() -> None:
    assert h.has_config_fields(ap.AutopilotConfig, "starting_capital_usd", "rebalance_deadband_pct")
    assert not h.has_config_fields(ap.AutopilotConfig, "nonexistent_future_p0_field_xyz")
    cfg = h.build_config_if_supported(
        bp.BorosPaperConfig,
        max_slots=2,
        nonexistent_future_field=123,
    )
    assert cfg.max_slots == 2

    @dataclass
    class _CfgWithInitFalse:
        alpha: int = 1
        derived: int = field(init=False, default=99)

    assert h.has_config_fields(_CfgWithInitFalse, "alpha")
    assert not h.has_config_fields(_CfgWithInitFalse, "derived")
    built = h.build_config_if_supported(_CfgWithInitFalse, alpha=7, derived=123)
    assert built.alpha == 7
    assert built.derived == 99


def test_book_fetcher_returns_fresh_non_aliasing_copies() -> None:
    src_bids, src_asks = h.make_l2_book(2500.0, spread_bps=4.0, levels=5)
    orig_bid_len = len(src_bids)
    orig_ask_len = len(src_asks)
    bf = h.make_book_fetcher({"ETH": (src_bids, src_asks)})

    # Mutating caller's input lists after construction must not affect fetcher
    src_bids.clear()
    src_asks.append((9999.0, 1.0))
    eth_bids1, eth_asks1 = bf("ETH")
    assert len(eth_bids1) == orig_bid_len
    assert len(eth_asks1) == orig_ask_len

    # Mutating returned lists must not bleed across subsequent mapped or default calls
    eth_bids1.clear()
    eth_asks1.append((8888.0, 2.0))
    eth_bids2, eth_asks2 = bf("ETH")
    assert len(eth_bids2) == orig_bid_len
    assert len(eth_asks2) == orig_ask_len

    def_bids1, def_asks1 = bf("UNKNOWN_A")
    def_len = len(def_bids1)
    def_bids1.append((1.0, 1.0))
    def_asks1.clear()
    def_bids2, def_asks2 = bf("UNKNOWN_B")
    assert len(def_bids2) == def_len
    assert len(def_asks2) == def_len


def test_boros_paper_tick_smoke(e2e_sleeve_dirs: dict[str, Path], e2e_base_now_ms: int) -> None:
    snap = h.make_boros_snapshot(
        [
            h.make_boros_market(
                market_id=101,
                days_to_maturity=28.0,
                best_bid_apr_pct=24.0,
                best_ask_apr_pct=24.5,
                floating_apr_pct=8.0,
            )
        ],
        observed_at_ms=e2e_base_now_ms,
    )
    res = bp.run_boros_paper_tick(
        state_dir=e2e_sleeve_dirs["hl_boros_paper"],
        now_ms=e2e_base_now_ms,
        snapshot=snap,
    )
    assert res["status"] != "duplicate_hour_skipped"
    persisted = h.read_state_json(e2e_sleeve_dirs["hl_boros_paper"] / "state.json")
    assert persisted["equity_usd"] > 0.0
    assert len(persisted["positions"]) == 1


def test_hip3_paper_tick_smoke(
    e2e_sleeve_dirs: dict[str, Path],
    e2e_book_fetcher,
    e2e_base_now_ms: int,
) -> None:
    short_m, long_m = h.make_hip3_market_pair(
        "NVDA",
        short_apr_pct=55.0,
        long_apr_pct=5.0,
        oracle_div_bps=1.0,
        growth_mode=True,
    )
    cfg = h3p.Hip3PaperConfig(min_clean_streak=2, min_streak_spacing_hours=0.5)
    h3p.run_hip3_paper_tick(
        state_dir=e2e_sleeve_dirs["hl_hip3_paper"],
        cfg=cfg,
        now_ms=e2e_base_now_ms,
        markets=[short_m, long_m],
        book_fetcher=e2e_book_fetcher,
    )
    res2 = h3p.run_hip3_paper_tick(
        state_dir=e2e_sleeve_dirs["hl_hip3_paper"],
        cfg=cfg,
        now_ms=e2e_base_now_ms + 3_600_000,
        markets=[short_m, long_m],
        book_fetcher=e2e_book_fetcher,
    )
    assert res2["status"] != "duplicate_hour_skipped"
    persisted = h.read_state_json(e2e_sleeve_dirs["hl_hip3_paper"] / "state.json")
    assert "NVDA" in persisted["positions"]


def test_cross_dex_paper_tick_smoke(
    e2e_sleeve_dirs: dict[str, Path],
    e2e_book_fetcher,
    e2e_base_now_ms: int,
) -> None:
    hl_q = {"ETH": h.make_dex_quote("hyperliquid", "ETH", mark_px=2500.0, funding_apr_pct=45.0)}
    lt_q = {"ETH": h.make_dex_quote("lighter", "ETH", mark_px=2500.0, funding_apr_pct=5.0)}
    cfg = xdp.CrossDexPaperConfig(min_persistence_ticks=1, enable_extended=False)
    res = xdp.run_cross_dex_paper_tick(
        None,  # type: ignore[arg-type]
        state_dir=e2e_sleeve_dirs["hl_cross_dex_paper"],
        cfg=cfg,
        now_ms=e2e_base_now_ms,
        hl_quotes=hl_q,
        lighter_quotes=lt_q,
        extended_quotes={},
        book_fetcher=e2e_book_fetcher,
    )
    assert res["status"] != "duplicate_hour_skipped"
    persisted = h.read_state_json(e2e_sleeve_dirs["hl_cross_dex_paper"] / "state.json")
    assert "ETH" in persisted["positions"]


def test_cex_dex_paper_tick_smoke(
    e2e_sleeve_dirs: dict[str, Path],
    e2e_book_fetcher,
    e2e_base_now_ms: int,
) -> None:
    hl_q = {"ETH": h.make_dex_quote("hyperliquid", "ETH", mark_px=2500.0, funding_apr_pct=120.0)}
    cex_q = {"binance": {"ETH": h.make_dex_quote("binance", "ETH", raw_symbol="ETHUSDT", mark_px=2500.0, funding_apr_pct=5.0)}}
    cfg = cdp.CexDexPaperConfig(min_persistence_ticks=1)
    res = cdp.run_cex_dex_paper_tick(
        state_dir=e2e_sleeve_dirs["hl_cex_dex_paper"],
        cfg=cfg,
        now_ms=e2e_base_now_ms,
        hl_quotes=hl_q,
        cex_quotes_by_venue=cex_q,
        book_fetcher=e2e_book_fetcher,
    )
    assert res["status"] != "duplicate_hour_skipped"
    persisted = h.read_state_json(e2e_sleeve_dirs["hl_cex_dex_paper"] / "state.json")
    assert "ETH" in persisted["positions"]


def test_spot_perp_paper_tick_smoke(
    e2e_sleeve_dirs: dict[str, Path],
    e2e_book_fetcher,
    e2e_base_now_ms: int,
) -> None:
    markets = h.make_spot_perp_markets()
    cfg = spa.SpotPerpPaperConfig(min_clean_streak=1, enforce_settlement_window=False)
    res = spa.run_spot_perp_paper_tick(
        state_dir=e2e_sleeve_dirs["hl_spot_perp_paper"],
        cfg=cfg,
        now_ms=e2e_base_now_ms,
        markets=markets,
        book_fetcher=e2e_book_fetcher,
        hlp_summary=(12.0, 100_000_000.0),
    )
    assert res["status"] != "duplicate_hour_skipped"
    persisted = h.read_state_json(e2e_sleeve_dirs["hl_spot_perp_paper"] / "state.json")
    assert persisted["equity_usd"] > 0.0
    assert len(persisted["positions"]) >= 1


def test_stat_arb_multi_tick_smoke(e2e_sleeve_dirs: dict[str, Path], e2e_base_now_ms: int) -> None:
    c_a, c_b = h.make_cointegrated_candles(n_bars=90, shock_z=2.3, seed=7)
    assert sa.compute_adf_tstat(np.log(c_a) - np.log(c_b)) is not None

    for seed in (42, 9):
        div_a, div_b = h.make_divergent_candles(n_bars=90, seed=seed)
        div_spread = np.log(div_a) - np.log(div_b)
        div_adf = sa.compute_adf_tstat(div_spread)
        div_hurst = sa.compute_hurst_exponent(div_spread)
        assert div_adf is not None and div_adf > -1.5, f"Expected non-stationary ADF > -1.5 for seed={seed}, got {div_adf}"
        assert div_hurst is not None and div_hurst >= 0.55, f"Expected persistent Hurst >= 0.55 for seed={seed}, got {div_hurst}"

    candles = {"ETH": c_a, "BTC": c_b}
    marks = {"ETH": c_a[-1], "BTC": c_b[-1]}
    res1 = sa.run_stat_arb_paper_tick(
        state_dir=e2e_sleeve_dirs["hl_stat_arb_paper"],
        now_ms=e2e_base_now_ms,
        pairs=(("ETH", "BTC"),),
        candle_closes=candles,
        live_marks=marks,
        funding_rates_h={"ETH": 0.0, "BTC": 0.0},
    )
    assert res1["status"] != "duplicate_hour_skipped"
    assert "ETH/BTC" in res1["state"]["positions"]

    # Same UTC hour must skip idempotently
    dup = sa.run_stat_arb_paper_tick(
        state_dir=e2e_sleeve_dirs["hl_stat_arb_paper"],
        now_ms=e2e_base_now_ms + 60_000,
        pairs=(("ETH", "BTC"),),
        candle_closes=candles,
        live_marks=marks,
        funding_rates_h={"ETH": 0.0, "BTC": 0.0},
    )
    assert dup["status"] == "duplicate_hour_skipped"

    # +1h cadence advances ledger cleanly
    res2 = sa.run_stat_arb_paper_tick(
        state_dir=e2e_sleeve_dirs["hl_stat_arb_paper"],
        now_ms=e2e_base_now_ms + 3_600_000,
        pairs=(("ETH", "BTC"),),
        candle_closes=candles,
        live_marks=marks,
        funding_rates_h={"ETH": 0.0, "BTC": 0.0},
    )
    assert res2["status"] != "duplicate_hour_skipped"


def test_as_mm_tkan_and_decay_smoke() -> None:
    rng = np.random.default_rng(11)
    X = rng.normal(0.0, 1.0, size=(80, 12))
    y = 0.8 * X[:, 0] - 0.4 * X[:, 1] + rng.normal(0.0, 0.2, size=80)
    model = tkan.TemporalKANSplineForecaster(n_knots=5, lags=(0, 1, 4))
    fit_info = model.fit(X, y)
    assert model.is_fitted
    assert fit_info["n_samples"] == 80
    tilt_bps = model.predict_one(X[-1])

    mon = tkan.RollingAlphaDecayMonitor(window_size=30, min_samples=10)
    for i in range(15):
        snap_dec = mon.update(float(y[i]), float(y[i]))
    assert snap_dec.samples == 15
    assert snap_dec.confidence_scale > 0.0

    book = h.make_as_l2_snapshot("ETH", mid_px=2500.0, spread_bps=10.0)
    spec = h.make_asset_spec("ETH", sz_decimals=3, max_leverage=25, growth_mode=True)
    dec = mm_as.compute_as_quotes(
        book,
        spec,
        inventory_sz=0.0,
        sigma_tau_bps=10.0,
        params=mm_as.ASParams(hip3_growth_mode=True),
        tkan_tilt_bps=tilt_bps,
    )
    assert dec.halt_reason is None
    assert dec.bid_px is not None and dec.ask_px is not None
    assert dec.bid_px <= book.best_bid
    assert dec.ask_px >= book.best_ask


def test_testnet_executor_and_circuit_breaker_smoke(
    e2e_data_root: Path,
    e2e_dry_run_adapter: te.DryRunAdapter,
    e2e_base_now_ms: int,
) -> None:
    account = h.make_account_snapshot(equity_usd=10_000.0, free_margin_usd=9_000.0, observed_at_ms=e2e_base_now_ms)
    meta = {"ETH": h.make_asset_spec("ETH", sz_decimals=3), "BTC": h.make_asset_spec("BTC", sz_decimals=4)}
    bbo = h.make_testnet_bbo({"ETH": 2500.0, "BTC": 80_000.0}, observed_ms=e2e_base_now_ms)
    depths = h.make_book_depths(["ETH", "BTC"], depth_usd=50_000.0)
    res = te.execute_rebalance_cycle(
        account,
        {"ETH": 0.15, "BTC": -0.15},
        meta,
        bbo,
        e2e_dry_run_adapter,
        limits=te.RiskLimits(),
        data_root=e2e_data_root,
        audit_log_path=e2e_data_root / "hl_testnet_audit.jsonl",
        now_ms=e2e_base_now_ms,
        book_depth_usd=depths,
    )
    assert res["status"] == "ok"
    assert res["violations"] == []
    assert res["placed_count"] >= 2
    assert all(o["tif"] == "Alo" for o in res["orders"])

    # Circuit breaker evaluation & latching
    cb_res = cb.evaluate_global_circuit_breaker(e2e_data_root, now_ms=e2e_base_now_ms)
    assert cb_res["severity"] == "ok"
    assert cb.is_entries_halted(e2e_data_root, now_ms=e2e_base_now_ms)[0] is False
    h.assert_circuit_breaker_latches(e2e_data_root, now_ms=e2e_base_now_ms)


def test_hyperevm_defi_offline_mock_transport_smoke(e2e_hyperevm_client) -> None:
    snap = evm.run_hyperevm_defi_scan(
        client=e2e_hyperevm_client,
        rpc_url="https://mock-rpc.local/evm",
        info_url="https://mock-core.local/info",
        candidate_urls=("https://mock-rpc.local/evm", "https://mock-rpc-2.local/evm"),
    )
    assert snap.chain.chain_id == 999
    assert snap.chain.block_number == 123_456
    assert len(snap.l1_read_oracles) == 4
    assert len(snap.evm_arb) > 0
    md = evm.format_hyperevm_defi_markdown(snap)
    h.assert_no_secrets_in_text(md)
    h.assert_no_secrets_in_text(json.dumps(snap.to_dict()))


def test_autopilot_tick_and_seed_helpers_smoke(
    e2e_data_root: Path,
    e2e_daily_closes: dict[str, list[float]],
    e2e_base_now_ms: int,
) -> None:
    h.seed_sleeve_state(
        e2e_data_root,
        "spot_perp_paper",
        equity_usd=100_000.0,
        positions={"ETH": {"notional": 40_000.0}},
        tick_returns=[0.0005] * 12,
        base_ts_ms=e2e_base_now_ms,
    )
    h.seed_sleeve_state(
        e2e_data_root,
        "stat_arb_paper",
        equity_usd=100_000.0,
        positions={"ETH/BTC": {"notional": 20_000.0}},
        tick_returns=[0.0004] * 12,
        base_ts_ms=e2e_base_now_ms,
    )
    sleeves = ap.collect_desk_sleeve_metrics(e2e_data_root)
    weights = ap.compute_autopilot_target_weights(sleeves)
    assert abs(sum(weights.values()) - 1.0) < 1e-3

    res = ap.run_autopilot_tick(
        data_root=e2e_data_root,
        now_ms=e2e_base_now_ms,
        daily_closes=e2e_daily_closes,
    )
    assert res.get("status") != "duplicate_tick_skipped"
    persisted = h.read_state_json(e2e_data_root / "hl_autopilot" / "state.json")
    assert persisted["equity_usd"] > 0.0


def test_security_invariants_and_isolated_typer_cli(
    e2e_data_root: Path,
    e2e_sleeve_dirs: dict[str, Path],
    e2e_base_now_ms: int,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    before_repo_data = _snapshot_repo_data_tree(h.REPO_WORKTREE_ROOT)
    h.assert_testnet_hard_pinned()

    # URL-path / query-string API key detection in assert_no_secrets_in_text
    for leaked_url in (
        "https://hyperliquid-mainnet.g.alchemy.com/v2/mySecretAlchemyKey1234567890",
        "https://rpc.example.com/evm?apikey=mySecretRpcApiKey987654321",
        "https://rpc.example.com/evm?api_key=mySecretRpcApiKey987654321",
    ):
        with pytest.raises(AssertionError):
            h.assert_no_secrets_in_text(f"rpc_url={leaked_url}")

    # load_script_module registers module in sys.modules
    boros_mod = h.load_script_module("run_hl_boros_paper_tick")
    assert sys.modules.get(boros_mod.__name__) is boros_mod

    # --help smoke on key Typer CLI runners
    r_ap = h.invoke_script_app("run_hl_autopilot_tick", ["--help"])
    assert r_ap.exit_code == 0
    r_sa = h.invoke_script_app("run_hl_stat_arb_paper_tick", ["--help"])
    assert r_sa.exit_code == 0

    # Isolated tick invocation via CLI using offline snapshot_path & temp root_dir
    # WITHOUT passing --state-dir so import-time Typer OptionInfo Path defaults are tested too.
    cli_root = tmp_path / "cli_isolated_root"
    snap = h.make_boros_snapshot(observed_at_ms=e2e_base_now_ms)
    snap_path = e2e_sleeve_dirs["hl_boros"] / "snapshot.json"
    h.write_state_json(snap_path, snap.to_dict())
    r_boros = h.invoke_script_app(
        "run_hl_boros_paper_tick",
        ["--snapshot-path", str(snap_path)],
        monkeypatch=monkeypatch,
        root_dir=cli_root,
    )
    assert r_boros.exit_code == 0, r_boros.output
    default_boros_dir = cli_root / "data" / "paper" / "hl_boros_paper"
    assert (default_boros_dir / "state.json").is_file()
    assert (default_boros_dir / "report.md").is_file()

    after_repo_data = _snapshot_repo_data_tree(h.REPO_WORKTREE_ROOT)
    assert after_repo_data == before_repo_data
