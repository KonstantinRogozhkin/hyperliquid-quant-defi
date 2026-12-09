"""Regression tests for Money Optimizations:
1. Eliminate phantom 100% netting / fee-savings inflation on hold ticks via
   per-strategy incremental intent tracking (`previous_strategy_positions_usd`).
2. Persist `strategy_positions_usd` & `structural_netting` (including XS-sleeve
   self-crossing telemetry) in `run_hl_unified_portfolio_tick.py` while keeping
   `promotion_gate` metrics honest across build, hold, and rebalance ticks.
3. Wire env-activated `HL_USE_LIVE_BORROW_RATES` (`hl_spot_perp_arb.py`) and
   `HL_FETCH_LIVE_USDT_USDC_FX` (`hl_cex_dex_paper.py`) plus `docker-compose.v2-dev.yml`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest
import yaml

from hl_quant import cross_dex_scanner as cds
from hl_quant import hl_cex_dex_paper as cdp
from hl_quant import hl_spot_perp_arb as spa
from hl_quant.data.borrow_rates_public import clear_borrow_cache
from hl_quant.data.fx_usdt_usdc import UsdtUsdcFxQuote, clear_fx_cache
from hl_quant.domain.contracts import TargetIntent
from hl_quant.portfolio.optimizer import PortfolioOptimizerConfig, UnifiedPortfolioOptimizer
from scripts.analytics import run_hl_unified_portfolio_tick as unified_cli

ROOT = Path(__file__).resolve().parents[1]


def _make_intent(
    strategy_id: str,
    symbol: str,
    signed_notional_usd: float,
    *,
    alpha_bps: float = 20.0,
) -> TargetIntent:
    side = "long" if signed_notional_usd > 0.0 else "short"
    signed_alpha = abs(alpha_bps) if signed_notional_usd > 0.0 else -abs(alpha_bps)
    return TargetIntent(
        strategy_id=strategy_id,
        symbol=symbol,
        side=side,
        alpha_bps=signed_alpha,
        horizon_hours=24.0,
        risk_budget_usd=abs(signed_notional_usd),
        target_signed_notional_usd=signed_notional_usd,
        confidence=1.0,
        urgency="batch_hourly",
        max_slip_bps=8.0,
        ts_ms=1_796_600_000_000,
    )


# =========================================================================== 1. Optimizer Incremental Netting


def test_optimizer_incremental_netting_eliminates_phantom_hold_savings_and_captures_opposing_rebalance() -> None:
    cfg = PortfolioOptimizerConfig(
        risk_aversion_lambda=2.0,
        tc_aversion_gamma=1.0,
        default_one_way_cost_bps=3.0,
        max_coin_weight=0.10,
        max_gross_leverage=1.50,
        max_net_dollar_frac=0.02,
        max_net_beta=0.03,
        min_trade_notional_usd=25.0,
    )
    opt = UnifiedPortfolioOptimizer(cfg=cfg)
    equity = 100_000.0
    betas = {"BTC": 1.0, "ETH": 1.0, "SOL": 1.0}

    # Tick 1 (cold start): Strat A & B oppose on BTC (+10k vs -10k) and add ETH (+10k) / SOL (-10k)
    intents_t1 = [
        _make_intent("strat_a", "BTC", 10_000.0, alpha_bps=20.0),
        _make_intent("strat_b", "BTC", -10_000.0, alpha_bps=20.0),
        _make_intent("strat_a", "ETH", 10_000.0, alpha_bps=25.0),
        _make_intent("strat_b", "SOL", -10_000.0, alpha_bps=25.0),
    ]
    res1 = opt.optimize(
        intents_t1,
        equity_usd=equity,
        current_positions_usd={},
        previous_strategy_positions_usd={},
        betas_by_coin=betas,
    )
    # Gross build intent flow = 10k + 10k + 10k + 10k = 40k; BTC cancels completely -> real build netting!
    assert res1.gross_intent_flow_usd == pytest.approx(40_000.0, abs=1e-6)
    assert res1.net_delta_flow_usd < res1.gross_intent_flow_usd
    assert res1.pretrade_netting_efficiency_pct > 40.0
    assert res1.estimated_fee_savings_usd > 0.0

    prev_strat_t1 = {
        "strat_a": {"BTC": 10_000.0, "ETH": 10_000.0},
        "strat_b": {"BTC": -10_000.0, "SOL": -10_000.0},
    }

    # Tick 2 (Hold tick — unchanged intents, current_positions_usd = prev target_notionals_usd)
    res2 = opt.optimize(
        intents_t1,
        equity_usd=equity,
        current_positions_usd=res1.target_notionals_usd,
        previous_strategy_positions_usd=prev_strat_t1,
        betas_by_coin=betas,
    )
    assert res2.gross_intent_flow_usd == pytest.approx(0.0, abs=1e-9)
    assert res2.net_delta_flow_usd == pytest.approx(0.0, abs=1e-9)
    assert res2.pretrade_netting_efficiency_pct == pytest.approx(0.0, abs=1e-9)
    assert res2.estimated_fee_savings_usd == pytest.approx(0.0, abs=1e-9)

    # Tick 3 (Opposing incremental rebalance): Strat A buys +$5k BTC (+10k -> +15k), Strat B sells -$5k BTC (-10k -> -15k)
    intents_t3 = [
        _make_intent("strat_a", "BTC", 15_000.0, alpha_bps=20.0),
        _make_intent("strat_b", "BTC", -15_000.0, alpha_bps=20.0),
        _make_intent("strat_a", "ETH", 10_000.0, alpha_bps=25.0),
        _make_intent("strat_b", "SOL", -10_000.0, alpha_bps=25.0),
    ]
    res3 = opt.optimize(
        intents_t3,
        equity_usd=equity,
        current_positions_usd=res2.target_notionals_usd,
        previous_strategy_positions_usd=prev_strat_t1,
        betas_by_coin=betas,
    )
    assert res3.gross_intent_flow_usd == pytest.approx(10_000.0, abs=1e-6)
    assert res3.net_delta_flow_usd == pytest.approx(0.0, abs=1e-6)
    assert res3.pretrade_netting_efficiency_pct == pytest.approx(100.0, abs=1e-6)
    # 10,000 USD netted * 3.0 bps = $3.00 exact fee savings
    assert res3.estimated_fee_savings_usd == pytest.approx(3.0, abs=1e-6)


def test_optimizer_none_previous_strategy_positions_preserves_legacy_behavior() -> None:
    opt = UnifiedPortfolioOptimizer(cfg=PortfolioOptimizerConfig(default_one_way_cost_bps=3.0))
    intents = [
        _make_intent("strat_a", "BTC", 10_000.0),
        _make_intent("strat_b", "BTC", -10_000.0),
    ]
    res = opt.optimize(
        intents,
        equity_usd=100_000.0,
        current_positions_usd={"BTC": 0.0},
        previous_strategy_positions_usd=None,
    )
    assert res.gross_intent_flow_usd == pytest.approx(20_000.0, abs=1e-6)
    assert res.pretrade_netting_efficiency_pct == pytest.approx(100.0, abs=1e-6)
    assert res.estimated_fee_savings_usd == pytest.approx(6.0, abs=1e-6)


# =========================================================================== 2. Unified Portfolio Tick Telemetry & Persistence


def _write_json(path: Path, doc: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, indent=2, sort_keys=True), encoding="utf-8")


def test_unified_portfolio_tick_persists_strategy_positions_structural_xs_netting_and_zero_phantom_hold(
    tmp_path: Path,
) -> None:
    data_root = tmp_path / "paper"
    data_root.mkdir(parents=True)
    now_ms = 1_796_600_000_000

    # Seed XS sleeves with strong cross-sleeve self-crossing + one non-XS carry sleeve
    _write_json(
        data_root / "hl_xsec_alpha_paper" / "state.json",
        {
            "betas": {"BTC": 1.0, "ETH": 1.05, "SOL": 1.25},
            "positions": {
                "BTC": {"coin": "BTC", "signed_notional_usd": 20_000.0, "alpha_bps": 20.0},
                "ETH": {"coin": "ETH", "signed_notional_usd": 15_000.0, "alpha_bps": 22.0},
                "SOL": {"coin": "SOL", "signed_notional_usd": -35_000.0, "alpha_bps": -22.0},
            },
        },
    )
    _write_json(
        data_root / "hl_xs_funding_vr_paper" / "state.json",
        {
            "positions": {
                "BTC": {"coin": "BTC", "signed_notional_usd": -20_000.0, "alpha_bps": -18.0},
                "ETH": {"coin": "ETH", "signed_notional_usd": -10_000.0, "alpha_bps": -16.0},
                "SOL": {"coin": "SOL", "signed_notional_usd": 30_000.0, "alpha_bps": 18.0},
            },
        },
    )
    _write_json(
        data_root / "hl_spot_perp_paper" / "state.json",
        {
            "positions": {
                "ETH": {"base_symbol": "ETH", "direction": "forward", "perp_notional_usd": 10_000.0},
            },
        },
    )

    opt_cfg = PortfolioOptimizerConfig(
        max_coin_weight=0.20,
        max_gross_leverage=1.50,
        max_net_dollar_frac=0.02,
        max_net_beta=0.03,
        min_trade_notional_usd=25.0,
    )

    # Tick 1 (initial build)
    res1 = unified_cli.run_unified_portfolio_tick(
        data_root,
        equity_usd=250_000.0,
        now_ms=now_ms,
        optimizer_cfg=opt_cfg,
    )
    assert "strategy_positions_usd" in res1
    assert res1["strategy_positions_usd"]["hl_xsec_alpha_paper"]["BTC"] == pytest.approx(20_000.0)
    assert res1["strategy_positions_usd"]["hl_xs_funding_vr_paper"]["BTC"] == pytest.approx(-20_000.0)
    assert res1["strategy_positions_usd"]["hl_spot_perp_paper"]["ETH"] == pytest.approx(-10_000.0)

    # Structural netting exact math:
    # XS gross = 20k + 15k + 35k + 20k + 10k + 30k = 130k
    # XS net = |0 BTC| + |+5k ETH| + |-5k SOL| = 10k -> opposing = 120k (92.3077%)
    # All gross = 130k + 10k = 140k
    # All net = |0 BTC| + |-5k ETH| + |-5k SOL| = 10k -> opposing = 130k (92.8571%)
    sn1 = res1["structural_netting"]
    assert sn1["gross_book_notional_usd"] == pytest.approx(140_000.0)
    assert sn1["net_book_notional_usd"] == pytest.approx(10_000.0)
    assert sn1["opposing_sleeve_flow_usd"] == pytest.approx(130_000.0)
    assert sn1["structural_netting_efficiency_pct"] == pytest.approx(130_000.0 / 140_000.0 * 100.0, abs=1e-3)
    assert sn1["xs_gross_book_usd"] == pytest.approx(130_000.0)
    assert sn1["xs_net_book_usd"] == pytest.approx(10_000.0)
    assert sn1["xs_opposing_flow_usd"] == pytest.approx(120_000.0)
    assert sn1["xs_structural_netting_pct"] == pytest.approx(120_000.0 / 130_000.0 * 100.0, abs=1e-3)

    assert res1["gross_intent_flow_usd"] == pytest.approx(140_000.0)
    assert res1["pretrade_netting_efficiency_pct"] > 50.0
    assert res1["estimated_fee_savings_usd"] > 0.0

    # Tick 2 (identical legacy state.json files -> hold tick, ZERO phantom netting / fee savings!)
    res2 = unified_cli.run_unified_portfolio_tick(
        data_root,
        equity_usd=250_000.0,
        now_ms=now_ms + 3_600_000,
        optimizer_cfg=opt_cfg,
    )
    assert res2["gross_intent_flow_usd"] == pytest.approx(0.0)
    assert res2["net_delta_flow_usd"] == pytest.approx(0.0)
    assert res2["pretrade_netting_efficiency_pct"] == pytest.approx(0.0)
    assert res2["estimated_fee_savings_usd"] == pytest.approx(0.0)
    # Standing structural cross-sleeve netting remains accurately visible on hold tick
    assert res2["structural_netting"] == sn1

    # Promotion gate compatibility: hold tick doesn't drag down avg_pretrade_netting_efficiency_pct
    # and doesn't inflate cumulative_fee_savings_usd!
    pg2 = res2["promotion_gate"]["summary_metrics"]
    assert pg2["clean_shadow_ticks"] == 2
    assert pg2["avg_pretrade_netting_efficiency_pct"] == pytest.approx(
        res1["pretrade_netting_efficiency_pct"], abs=1e-3
    )
    assert pg2["cumulative_fee_savings_usd"] == pytest.approx(res1["estimated_fee_savings_usd"], abs=1e-3)


# =========================================================================== 3. Env-Activated Live Borrow Rates


def test_spot_perp_env_flag_activates_live_borrow_rates_cleanly(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clear_borrow_cache()
    ts_ms = 1_770_000_000_000
    markets = [
        {
            "base_symbol": "HYPE",
            "spot_pair": "@107",
            "spot_token": "HYPE",
            "quote_token": "USDC",
            "is_proxy_hedge": False,
            "only_isolated": False,
            "max_leverage": 10,
            "spot_mid_px": 25.0,
            "perp_mark_px": 25.0,
            "perp_oracle_px": 25.0,
            "funding_rate_h": -40.0 / (spa.HOURS_PER_YEAR * 100.0),
            "spot_day_vol_usd": 10_000_000.0,
            "perp_day_vol_usd": 50_000_000.0,
            "perp_oi_usd": 20_000_000.0,
        }
    ]

    def _book(_coin: str) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
        return ([(24.999, 50_000.0)], [(25.001, 50_000.0)])

    cfg = spa.SpotPerpPaperConfig(
        enable_reverse_carry=True,
        use_live_borrow_rates=False,  # Default off in config
        default_spot_borrow_apr_pct=5.0,
        enforce_half_life_gate=False,
        enforce_pre_settlement_ewma_filter=False,
        require_hlp_hurdle=False,
        require_capital_adjusted_hurdle=False,
        min_clean_streak=1,
    )

    http_calls: list[str] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        req_type = str(body.get("type") or "")
        http_calls.append(req_type)
        if req_type == "allBorrowLendReserveStates":
            return httpx.Response(
                200,
                json=[
                    [
                        1,
                        {
                            "borrowYearlyRate": "0.125",
                            "supplyYearlyRate": "0.05",
                            "totalSupplied": "40000",
                            "totalBorrowed": "20000",
                            "oraclePx": "25.0",
                        },
                    ]
                ],
            )
        if req_type == "spotMeta":
            return httpx.Response(200, json={"tokens": [{"index": 1, "name": "HYPE"}]})
        return httpx.Response(404)

    with httpx.Client(transport=httpx.MockTransport(_handler)) as client:
        # 1) Env unset -> inactive, zero borrow HTTP calls, uses flat default 5.0%
        monkeypatch.delenv("HL_USE_LIVE_BORROW_RATES", raising=False)
        snap_off = spa.scan_spot_perp_opportunities(
            client,
            cfg=cfg,
            markets=markets,
            book_fetcher=_book,
            hlp_summary=(8.0, 100_000_000.0),
            now_ms=ts_ms,
        )
        assert http_calls == []
        assert snap_off.opportunities[0].borrow_apr_pct == pytest.approx(5.0)
        assert snap_off.opportunities[0].borrow_rate_source is None

        # 2) Env set to "true" -> activates live borrow fetch cleanly in scan & paper tick
        monkeypatch.setenv("HL_USE_LIVE_BORROW_RATES", "true")
        snap_on = spa.scan_spot_perp_opportunities(
            client,
            cfg=cfg,
            markets=markets,
            book_fetcher=_book,
            hlp_summary=(8.0, 100_000_000.0),
            now_ms=ts_ms,
        )
        assert "allBorrowLendReserveStates" in http_calls
        assert snap_on.opportunities[0].borrow_apr_pct == pytest.approx(12.5)
        assert snap_on.opportunities[0].borrow_rate_source == "hypercore"

        res_tick = spa.run_spot_perp_paper_tick(
            client,
            state_dir=tmp_path / "env_borrow_tick",
            cfg=cfg,
            now_ms=ts_ms,
            markets=markets,
            book_fetcher=_book,
            hlp_summary=(8.0, 100_000_000.0),
        )
        assert res_tick["status"] == "ok"
        pos = res_tick["state"]["positions"]["HYPE"]
        assert pos["borrow_apr_pct"] == pytest.approx(12.5)
        assert pos["borrow_rate_source"] == "hypercore"

        # 3) Explicit caller override use_live_borrow_rates=False beats env var
        http_calls.clear()
        snap_override = spa.scan_spot_perp_opportunities(
            client,
            cfg=cfg,
            markets=markets,
            book_fetcher=_book,
            hlp_summary=(8.0, 100_000_000.0),
            now_ms=ts_ms,
            use_live_borrow_rates=False,
        )
        assert http_calls == []
        assert snap_override.opportunities[0].borrow_apr_pct == pytest.approx(5.0)
        assert snap_override.opportunities[0].borrow_rate_source is None


# =========================================================================== 4. Env-Activated Live USDT/USDC FX


def test_cex_dex_env_flag_activates_live_usdt_usdc_fx_cleanly(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clear_fx_cache()
    ts_ms = 1_770_000_000_000
    hl_px = 100_000.0
    fx_rate = 1.0015
    cex_px_usdt = hl_px * fx_rate

    hl_quotes = {
        "BTC": cds.DexMarketQuote(
            dex="hyperliquid",
            coin="BTC",
            raw_symbol="BTC",
            mark_px=hl_px,
            oracle_px=hl_px,
            funding_rate_h=150.0 / (cds.HOURS_PER_YEAR * 100.0),
            funding_apr_pct=150.0,
            day_vol_usd=500_000_000.0,
            oi_usd=200_000_000.0,
            spread_bps=0.2,
        )
    }
    cex_quotes = {
        "binance": {
            "BTC": cds.DexMarketQuote(
                dex="binance",
                coin="BTC",
                raw_symbol="BTCUSDT",
                mark_px=cex_px_usdt,
                oracle_px=cex_px_usdt,
                funding_rate_h=10.0 / (cds.HOURS_PER_YEAR * 100.0),
                funding_apr_pct=10.0,
                day_vol_usd=900_000_000.0,
                oi_usd=500_000_000.0,
                spread_bps=0.2,
            )
        }
    }

    def _books(venue: str, _sym: str, _coin: str = "") -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
        if venue == "hyperliquid":
            return ([(99_999.0, 5.0)], [(100_001.0, 5.0)])
        return ([(cex_px_usdt - 1.0, 5.0)], [(cex_px_usdt + 1.0, 5.0)])

    cfg = cdp.CexDexPaperConfig(
        enabled_cex_venues=("binance",),
        min_persistence_ticks=1,
        use_ewma_entry_gate=False,
        min_exec_basis_bps=-3.0,
        max_payback_hours=24.0,
        use_passive_alo=False,
        use_hl_maker_fee=False,
        use_maker_fees=False,
        entry_mode="taker",
    )

    fx_calls: list[int] = []

    def _fake_fetch_fx(*, client: Any = None, now_ms: int | None = None, **_kw: Any) -> UsdtUsdcFxQuote:
        del client
        fx_calls.append(int(now_ms or 0))
        return UsdtUsdcFxQuote(
            usdt_per_usdc=fx_rate,
            usdc_per_usdt=round(1.0 / fx_rate, 8),
            peg_deviation_bps=15.0,
            sources={"binance": fx_rate},
            is_fallback=False,
            ts_ms=ts_ms,
        )

    monkeypatch.setattr(cdp, "fetch_usdt_usdc_fx_rate", _fake_fetch_fx)

    # 1) Env unset -> inactive, zero live FX calls, deterministic fallback 1.0
    monkeypatch.delenv("HL_FETCH_LIVE_USDT_USDC_FX", raising=False)
    res_off = cdp.run_cex_dex_paper_tick(
        state_dir=tmp_path / "fx_env_off",
        cfg=cfg,
        now_ms=ts_ms,
        hl_quotes=hl_quotes,
        cex_quotes_by_venue=cex_quotes,
        book_fetcher=_books,
    )
    assert fx_calls == []
    assert res_off["state"]["usdt_usdc_fx_rate"] == pytest.approx(1.0)
    assert "BTC" not in res_off["state"]["positions"]

    # 2) Env set to "true" -> triggers live FX fetch, eliminates 15 bps phantom basis, opens BTC cleanly
    monkeypatch.setenv("HL_FETCH_LIVE_USDT_USDC_FX", "true")
    res_on = cdp.run_cex_dex_paper_tick(
        state_dir=tmp_path / "fx_env_on",
        cfg=cfg,
        now_ms=ts_ms,
        hl_quotes=hl_quotes,
        cex_quotes_by_venue=cex_quotes,
        book_fetcher=_books,
    )
    assert len(fx_calls) == 1
    assert res_on["state"]["usdt_usdc_fx_rate"] == pytest.approx(1.0015)
    assert res_on["state"]["fx_peg_deviation_bps"] == pytest.approx(15.0)
    assert "BTC" in res_on["state"]["positions"]

    # 3) Explicit usdt_usdc_fx override takes precedence even when env is "true"
    fx_calls.clear()
    res_override = cdp.run_cex_dex_paper_tick(
        state_dir=tmp_path / "fx_env_override",
        cfg=cfg,
        now_ms=ts_ms,
        hl_quotes=hl_quotes,
        cex_quotes_by_venue=cex_quotes,
        book_fetcher=_books,
        usdt_usdc_fx=1.0,
    )
    assert fx_calls == []
    assert res_override["state"]["usdt_usdc_fx_rate"] == pytest.approx(1.0)


# =========================================================================== 5. Dev Compose Stack Env Flags & Safety


def test_docker_compose_v2_dev_wires_live_borrow_and_fx_flags_preserving_safety() -> None:
    doc = yaml.safe_load((ROOT / "docker-compose.v2-dev.yml").read_text(encoding="utf-8"))
    services = doc["services"]

    for worker in ("worker-exec", "worker-batch"):
        env = services[worker]["environment"]
        assert env["HL_USE_LIVE_BORROW_RATES"] == "true"
        assert env["HL_FETCH_LIVE_USDT_USDC_FX"] == "true"
        assert env["HL_ENABLE_TESTNET_EXECUTION"] == "false"
        assert env["HL_TELEGRAM_ENABLED"] == "false"

    # Backend remains strictly read-only mounted
    assert "./data-v2-dev:/app/data:ro" in services["backend"]["volumes"]
