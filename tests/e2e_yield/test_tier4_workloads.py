"""Tier 4 Realistic Multi-Tick Portfolio Workload E2E tests (10 scenarios).

Strictly opaque-box: exercises public ``src/hl_quant/`` APIs, real Typer CLI runners via
``helpers.invoke_script_app``, and persisted JSON/Parquet state under isolated ``tmp_path`` roots.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import time
from typing import Any

import httpx
import numpy as np
import pandas as pd
import pytest

from hl_quant import hl_analytics_risk as ar
from hl_quant import hl_autopilot as ap
from hl_quant import hl_boros_paper as bp
from hl_quant import hl_cex_dex_paper as cdp
from hl_quant import hl_cross_dex_paper as xdp
from hl_quant import hl_hip3_paper as h3p
from hl_quant import hl_hyperevm_defi as evm
from hl_quant import hl_lob_tkan as tkan
from hl_quant import hl_mm_avellaneda_stoikov as mm
from hl_quant import hl_payback as pb
from hl_quant import hl_portfolio_netting as pn
from hl_quant import hl_spot_perp_arb as spa
from hl_quant import hl_stat_arb_paper as sa
from hl_quant import hl_testnet_executor as te
from hl_quant import hl_testnet_risk as tr
from tests.e2e_yield import helpers as h


def _wall_clock_anchor_15_utc() -> int:
    """Return :15 UTC of the previous completed UTC hour so final wall-clock CLI ticks advance monotonically."""
    now_ms = int(time.time() * 1000)
    return (now_ms // 3_600_000) * 3_600_000 - 45 * 60_000


def _correlated_and_orthogonal_returns(n_days: int = 25, *, seed: int = 29) -> tuple[list[float], list[float], list[float]]:
    rng = np.random.default_rng(seed)
    f_common = rng.normal(0.0, 0.004, size=n_days)
    e1 = rng.normal(0.0, 0.0012, size=n_days)
    e2 = rng.normal(0.0, 0.0012, size=n_days)
    orth = rng.normal(0.0, 0.0042, size=n_days)

    def _scale(arr: np.ndarray) -> list[float]:
        c = arr - float(np.mean(arr))
        sd = float(np.std(c, ddof=1)) or 1.0
        return [round(float(x * (0.004 / sd) + 0.0008), 6) for x in c]

    denom = max(float(np.var(f_common)) * (n_days - 1), 1e-12)
    orth_c = orth - (float(np.dot(orth - np.mean(orth), f_common - np.mean(f_common))) / denom) * (f_common - np.mean(f_common))
    return _scale(f_common + e1), _scale(f_common + e2), _scale(orth_c)


def _install_autopilot_mock_http(
    monkeypatch: pytest.MonkeyPatch,
    daily_closes: dict[str, list[float]],
    now_ms: int,
) -> None:
    orig_client_cls = httpx.Client

    def _factory(*_args: Any, **_kwargs: Any) -> httpx.Client:
        day_ms = 86_400_000
        today_open = (now_ms // day_ms) * day_ms
        n_days = max((len(v) for v in daily_closes.values()), default=65)
        start_open = today_open - n_days * day_ms
        mids_map = {c: str(vals[-1]) for c, vals in daily_closes.items() if vals}
        universe = [{"name": c, "szDecimals": 2, "maxLeverage": 25} for c in daily_closes]
        ctxs = [
            {
                "markPx": str(vals[-1]),
                "midPx": str(vals[-1]),
                "oraclePx": str(vals[-1]),
                "funding": "0.000015",
                "premium": "0.0001",
                "openInterest": "25000000",
                "dayNtlVlm": "50000000",
            }
            for vals in daily_closes.values()
        ]

        def _handler(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content.decode("utf-8")) if request.content else {}
            rt = body.get("type")
            if rt == "candleSnapshot":
                coin = str((body.get("req") or {}).get("coin") or "BTC")
                vals = daily_closes.get(coin, [100.0] * 65)
                offset = n_days - len(vals)
                bars = [
                    {"t": start_open + (offset + idx) * day_ms, "T": start_open + (offset + idx + 1) * day_ms - 1, "c": str(px)}
                    for idx, px in enumerate(vals)
                ]
                return httpx.Response(200, json=bars)
            if rt == "allMids":
                return httpx.Response(200, json=mids_map)
            if rt == "metaAndAssetCtxs":
                return httpx.Response(200, json=[{"universe": universe}, ctxs])
            if rt == "vaultDetails":
                return httpx.Response(
                    200,
                    json={
                        "name": "HLP",
                        "apr": 0.12,
                        "portfolio": [["allTime", {"accountValueHistory": [[now_ms, "100000000"]]}]],
                        "relationship": {"data": {"childAddresses": []}},
                    },
                )
            return httpx.Response(200, json={})

        return orig_client_cls(transport=httpx.MockTransport(_handler), timeout=5.0)

    monkeypatch.setattr(httpx, "Client", _factory)


# ===========================================================================
# Scenario 1 — Multi-week portfolio bootstrap, shrinkage, reserves, deadband, cooldown
# ===========================================================================


def test_tier4_s1_portfolio_bootstrap_shrinkage_reserves_deadband_cooldown(
    e2e_data_root: Path,
    e2e_daily_closes: dict[str, list[float]],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Scenario 1 (F1, F2, F3, F19): N=5->14->25 shrinkage, HLP/Tier-0 reserves, deadband, 72h cooldown & CLI."""
    r_sp, r_xd, r_h3 = _correlated_and_orthogonal_returns(n_days=25, seed=29)
    t_end = _wall_clock_anchor_15_utc()
    t0 = t_end - 84 * 3_600_000

    # Phase 1: N=5 shrinkage regime (lambda=1.0 -> off-diag=0.0)
    s5 = ar.compute_shrunk_correlation_matrix({"spot_perp_paper": r_sp[:5], "cross_dex_paper": r_xd[:5], "hip3_paper": r_h3[:5]})
    assert s5["global_overlap_days"] == 5
    assert s5["global_lambda"] == pytest.approx(1.0)
    assert s5["corr_matrix"][0][1] == pytest.approx(0.0)

    for name, eq, rets in (
        ("spot_perp_paper", 100_000.0, r_sp[:5]),
        ("cross_dex_paper", 50_000.0, r_xd[:5]),
        ("hip3_paper", 50_000.0, r_h3[:5]),
        ("stat_arb_paper", 50_000.0, [0.0006] * 4),
    ):
        h.seed_sleeve_state(
            e2e_data_root,
            name,
            equity_usd=eq,
            positions={"ETH": {"notional": eq * 0.7}},
            free_cash_usd=eq * 0.3,
            hlp_reserve_usd=0.0 if name == "spot_perp_paper" else None,
            tick_returns=rets,
            base_ts_ms=t0,
            tick_dt_hours=24.0,
        )

    cfg = ap.AutopilotConfig(
        target_weight_ewma_alpha=0.2,
        rebalance_deadband_pct=3.0,
        rebalance_l1_deadband_pct=8.0,
        min_rebalance_interval_hours=72.0,
        min_tick_spacing_min=0.0,
        min_history_ticks_for_opt=5,
        min_risk_parity_days=0.0,
        target_hlp_reserve_weight=0.09,
        max_hlp_reserve_weight=0.10,
        cta_max_leverage=0.0,
    )
    res_boot = ap.run_autopilot_tick(data_root=e2e_data_root, cfg=cfg, now_ms=t0, daily_closes=e2e_daily_closes)
    tw_boot = res_boot["state"]["target_weights"]
    assert res_boot["state"]["rebalances_count"] == 0
    assert 0.08 - 1e-4 <= tw_boot["hlp_savings_reserve"] <= 0.10 + 1e-4
    assert 0.10 - 1e-4 <= tw_boot["tier0_lending_reserve"] <= 0.35 + 1e-4
    assert tw_boot["stat_arb_paper"] <= 0.08 + 1e-6
    assert sum(tw_boot.values()) == pytest.approx(1.0, abs=1e-4)

    # Phase 2: N=14 intermediate shrinkage regime (lambda = 1 - 14/30)
    s14 = ar.compute_shrunk_correlation_matrix({"spot_perp_paper": r_sp[:14], "cross_dex_paper": r_xd[:14], "hip3_paper": r_h3[:14]})
    assert s14["global_overlap_days"] == 14
    assert s14["global_lambda"] == pytest.approx(1.0 - 14.0 / 30.0, abs=1e-4)

    # Phase 3: N=25 full-sample regime (lambda=0.0, eigenvalues > 0, correlated sleeves penalized vs orthogonal)
    s25 = ar.compute_shrunk_correlation_matrix({"spot_perp_paper": r_sp, "cross_dex_paper": r_xd, "hip3_paper": r_h3})
    assert s25["global_overlap_days"] == 25
    assert s25["global_lambda"] == pytest.approx(0.0, abs=1e-6)
    eigs = np.linalg.eigvalsh(np.array(s25["corr_matrix"], dtype=float))
    assert float(np.min(eigs)) > 0.0

    for name, eq, rets in (
        ("spot_perp_paper", 100_000.0, r_sp),
        ("cross_dex_paper", 50_000.0, r_xd),
        ("hip3_paper", 50_000.0, r_h3),
    ):
        h.seed_sleeve_state(
            e2e_data_root,
            name,
            equity_usd=eq,
            positions={"ETH": {"notional": eq * 0.7}},
            free_cash_usd=eq * 0.3,
            hlp_reserve_usd=0.0 if name == "spot_perp_paper" else None,
            tick_returns=rets,
            base_ts_ms=t_end,
            tick_dt_hours=24.0,
        )

    sleeves_now = ap.collect_desk_sleeve_metrics(e2e_data_root)
    w_n5 = ap.compute_autopilot_target_weights(
        sleeves_now,
        cfg=cfg,
        daily_returns={"spot_perp_paper": r_sp[:5], "cross_dex_paper": r_xd[:5], "hip3_paper": r_h3[:5]},
    )
    w_n25 = ap.compute_autopilot_target_weights(
        sleeves_now,
        cfg=cfg,
        daily_returns={"spot_perp_paper": r_sp, "cross_dex_paper": r_xd, "hip3_paper": r_h3},
    )
    assert w_n25["hip3_paper"] > w_n5["hip3_paper"]

    # Phase 4: Sub-deadband drift -> hold; L1 drift inside 72h cooldown -> blocked; post-cooldown CLI -> rebalances
    ap_state_path = e2e_data_root / "hl_autopilot" / "state.json"
    st_sub = h.read_state_json(ap_state_path)
    gross = float(st_sub["gross_equity_usd"])
    st_sub["sleeve_allocations_usd"]["spot_perp_paper"] += 0.015 * gross
    st_sub["sleeve_allocations_usd"]["cross_dex_paper"] -= 0.015 * gross
    h.write_state_json(ap_state_path, st_sub)

    r_sub = ap.run_autopilot_tick(data_root=e2e_data_root, cfg=cfg, now_ms=t0 + 4 * 3_600_000, daily_closes=e2e_daily_closes)
    assert r_sub["state"]["risk_telemetry"]["rebalanced_this_tick"] is False
    assert r_sub["state"]["rebalances_count"] == 0

    # Trigger initial non-bootstrap rebalance #1 at t0 + 8h so last_rebalance_ms is stamped for the 72h cooldown window
    st_r1 = h.read_state_json(ap_state_path)
    gross_r1 = float(st_r1["gross_equity_usd"])
    st_r1["sleeve_allocations_usd"]["spot_perp_paper"] += 0.05 * gross_r1
    st_r1["sleeve_allocations_usd"]["hip3_paper"] = max(0.0, st_r1["sleeve_allocations_usd"]["hip3_paper"] - 0.05 * gross_r1)
    h.write_state_json(ap_state_path, st_r1)
    r_reb1 = ap.run_autopilot_tick(data_root=e2e_data_root, cfg=cfg, now_ms=t0 + 8 * 3_600_000, daily_closes=e2e_daily_closes)
    assert r_reb1["state"]["risk_telemetry"]["rebalanced_this_tick"] is True
    assert r_reb1["state"]["rebalances_count"] == 1

    # Inside 72h cooldown (+16h after rebalance #1): L1 drift >= 8% is blocked by 72h cooldown
    st_cd = h.read_state_json(ap_state_path)
    gross_cd = float(st_cd["gross_equity_usd"])
    st_cd["sleeve_allocations_usd"]["spot_perp_paper"] += 0.022 * gross_cd
    st_cd["sleeve_allocations_usd"]["cross_dex_paper"] += 0.022 * gross_cd
    st_cd["sleeve_allocations_usd"]["hip3_paper"] = max(0.0, st_cd["sleeve_allocations_usd"]["hip3_paper"] - 0.022 * gross_cd)
    st_cd["sleeve_allocations_usd"]["stat_arb_paper"] = max(0.0, st_cd["sleeve_allocations_usd"]["stat_arb_paper"] - 0.022 * gross_cd)
    h.write_state_json(ap_state_path, st_cd)

    r_cd = ap.run_autopilot_tick(data_root=e2e_data_root, cfg=cfg, now_ms=t0 + 24 * 3_600_000, daily_closes=e2e_daily_closes)
    assert r_cd["state"]["risk_telemetry"]["rebalanced_this_tick"] is False
    assert r_cd["state"]["rebalances_count"] == 1

    # Inject clean >= 3.5% drift and invoke real Typer CLI past 72h cooldown
    st_post = h.read_state_json(ap_state_path)
    gross_post = float(st_post["gross_equity_usd"])
    st_post["sleeve_allocations_usd"]["spot_perp_paper"] += 0.05 * gross_post
    st_post["sleeve_allocations_usd"]["hip3_paper"] = max(0.0, st_post["sleeve_allocations_usd"]["hip3_paper"] - 0.05 * gross_post)
    h.write_state_json(ap_state_path, st_post)

    _install_autopilot_mock_http(monkeypatch, e2e_daily_closes, int(time.time() * 1000))
    cli_res = h.invoke_script_app(
        "run_hl_autopilot_tick",
        [
            "--data-root", str(e2e_data_root),
            "--rebalance-deadband-pct", "3.0",
            "--rebalance-l1-deadband-pct", "8.0",
            "--min-rebalance-interval-hours", "72.0",
            "--target-weight-ewma-alpha", "0.2",
            "--max-rebalance-payback-days", "0",
            "--min-rebalance-gain-to-cost-ratio", "0",
            "--min-risk-parity-days", "0",
            "--enforce-readiness-caps",
        ],
        monkeypatch=monkeypatch,
        root_dir=tmp_path / "cli_ap",
    )
    assert cli_res.exit_code == 0, cli_res.output
    assert (e2e_data_root / "hl_autopilot" / "report.md").is_file()
    final_st = h.read_state_json(ap_state_path)
    assert final_st["risk_telemetry"]["rebalanced_this_tick"] is True
    assert final_st["rebalances_count"] == 2


# ===========================================================================
# Scenario 2 — 14-day Go-Live Gate progression & hard_limit_breach bypass
# ===========================================================================


def test_tier4_s2_go_live_gate_14d_progression_and_hard_breach_bypass(
    e2e_data_root: Path,
    e2e_base_now_ms: int,
    e2e_daily_closes: dict[str, list[float]],
) -> None:
    """Scenario 2 (F2, F3, F19): 5d pre-gate -> 16d Go-Live scaling via EWMA 0.2 -> look-through HLP -> hard breach."""
    t0 = e2e_base_now_ms
    for name in ("spot_perp_paper", "cross_dex_paper", "hip3_paper"):
        h.seed_sleeve_state(
            e2e_data_root,
            name,
            equity_usd=100_000.0,
            positions={"ETH": {"notional": 80_000.0}},
            free_cash_usd=20_000.0,
            hlp_reserve_usd=0.0 if name == "spot_perp_paper" else None,
            tick_returns=[0.0008] * 16,
            base_ts_ms=t0,
            tick_dt_hours=24.0,
        )
    # Young sleeves: 12 x 8h ticks = 4 calendar days (< 14 days Go-Live Gate, yet >= min_history_ticks_for_opt)
    for young in ("stat_arb_paper", "micro_alpha_paper"):
        h.seed_sleeve_state(
            e2e_data_root,
            young,
            equity_usd=100_000.0,
            positions={"BTC": {"notional": 40_000.0}},
            free_cash_usd=30_000.0,
            tick_returns=[0.0009] * 12,
            base_ts_ms=t0,
            tick_dt_hours=8.0,
        )

    cfg = ap.AutopilotConfig(
        target_weight_ewma_alpha=0.2,
        min_rebalance_interval_hours=72.0,
        min_tick_spacing_min=0.0,
        enable_go_live_gate_scaling=True,
        go_live_gate_min_days=14,
        target_hlp_reserve_weight=0.09,
        max_hlp_reserve_weight=0.10,
    )
    r_day5 = ap.run_autopilot_tick(data_root=e2e_data_root, cfg=cfg, now_ms=t0, daily_closes=e2e_daily_closes)
    assert r_day5["state"]["target_weights"]["stat_arb_paper"] <= 0.08 + 1e-6
    assert r_day5["state"]["target_weights"]["micro_alpha_paper"] <= 0.02 + 1e-6

    # Verify enable_go_live_gate_scaling=True is required to clamp pre-14d sleeves
    sleeves_day5 = ap.collect_desk_sleeve_metrics(e2e_data_root)
    cfg_no_gate = ap.AutopilotConfig(
        target_weight_ewma_alpha=0.2,
        min_rebalance_interval_hours=72.0,
        min_tick_spacing_min=0.0,
        enable_go_live_gate_scaling=False,
        go_live_gate_min_days=14,
        target_hlp_reserve_weight=0.09,
        max_hlp_reserve_weight=0.10,
    )
    w_no_gate = ap.compute_autopilot_target_weights(sleeves_day5, cfg=cfg_no_gate, go_live_gate={"ready_for_mainnet": False})
    assert w_no_gate["stat_arb_paper"] > 0.12

    # Extend stat_arb_paper & micro_alpha_paper to 16 consecutive daily rows (>= 14 days)
    t_gate = t0 + 73 * 3_600_000
    for mature in ("stat_arb_paper", "micro_alpha_paper"):
        h.seed_sleeve_state(
            e2e_data_root,
            mature,
            equity_usd=100_000.0,
            positions={"BTC": {"notional": 40_000.0}},
            free_cash_usd=30_000.0,
            tick_returns=[0.0010] * 16,
            base_ts_ms=t_gate,
            tick_dt_hours=24.0,
        )

    sa_hist: list[float] = []
    ma_hist: list[float] = []
    cur_t = t_gate
    for _step in range(6):
        res_step = ap.run_autopilot_tick(
            data_root=e2e_data_root,
            cfg=cfg,
            now_ms=cur_t,
            daily_closes=e2e_daily_closes,
        )
        sa_hist.append(float(res_step["state"]["target_weights"]["stat_arb_paper"]))
        ma_hist.append(float(res_step["state"]["target_weights"]["micro_alpha_paper"]))
        cur_t += 4 * 3_600_000

    assert all(sa_hist[i + 1] >= sa_hist[i] - 1e-6 for i in range(len(sa_hist) - 1))
    assert all(ma_hist[i + 1] >= ma_hist[i] - 1e-6 for i in range(len(ma_hist) - 1))
    assert 0.12 <= sa_hist[-1] <= 0.18 + 1e-6
    assert 0.03 <= ma_hist[-1] <= 0.05 + 1e-6

    pb_payload = pb.build_payback_payload(e2e_data_root)
    assert "go_live_gate" in pb_payload

    # Look-through HLP guard: inject 20% internal HLP in spot_perp_paper -> total look-through <= 10%
    sp_path = e2e_data_root / "hl_spot_perp_paper" / "state.json"
    sp_st = h.read_state_json(sp_path)
    sp_st["hlp_reserve_usd"] = 20_000.0
    h.write_state_json(sp_path, sp_st)

    r_hlp = ap.run_autopilot_tick(data_root=e2e_data_root, cfg=cfg, now_ms=cur_t, daily_closes=e2e_daily_closes)
    assert r_hlp["state"]["look_through_hlp_weight_pct"] <= 10.0 + 1e-3

    # Hard limit breach inside 72h cooldown: mutate crisis_cta to 8% (> 5% cap)
    ap_path = e2e_data_root / "hl_autopilot" / "state.json"
    ap_st = h.read_state_json(ap_path)
    ap_st["last_rebalance_ms"] = cur_t
    prev_rebals = int(ap_st["rebalances_count"])
    gross = float(ap_st["gross_equity_usd"])
    ap_st["sleeve_allocations_usd"]["crisis_cta"] = 0.08 * gross
    ap_st["sleeve_allocations_usd"]["spot_perp_paper"] = max(0.0, float(ap_st["sleeve_allocations_usd"]["spot_perp_paper"]) - 0.08 * gross)
    h.write_state_json(ap_path, ap_st)

    r_breach = ap.run_autopilot_tick(data_root=e2e_data_root, cfg=cfg, now_ms=cur_t + 4 * 3_600_000, daily_closes=e2e_daily_closes)
    assert r_breach["state"]["risk_telemetry"]["rebalanced_this_tick"] is True
    assert r_breach["state"]["risk_telemetry"]["rebalance_reason"] == "hard_limit_breach"
    assert r_breach["state"]["rebalances_count"] == prev_rebals + 1
    assert r_breach["state"]["target_weights"]["crisis_cta"] <= 0.05 + 1e-6


# ===========================================================================
# Scenario 3 — Idle-cash auto-sweep & 0-position Treasury across all 5 sleeves
# ===========================================================================


def test_tier4_s3_idle_cash_autosweep_and_centralized_treasury_pullback(
    e2e_data_root: Path,
    e2e_sleeve_dirs: dict[str, Path],
    e2e_book_fetcher,
    e2e_base_now_ms: int,
    e2e_daily_closes: dict[str, list[float]],
) -> None:
    """Scenario 3 (F3, F4, F9, F12): 0-pos centralized Treasury -> Autopilot zero double-count -> signal pullback."""
    t0 = e2e_base_now_ms
    sp_cfg = h.build_config_if_supported(
        spa.SpotPerpPaperConfig,
        starting_capital_usd=50_000.0,
        slot_equity_usd=10_000.0,
        min_clean_streak=1,
        enforce_settlement_window=False,
        enable_treasury_auto_sweep=True,
    )
    xd_cfg = h.build_config_if_supported(
        xdp.CrossDexPaperConfig,
        starting_capital_usd=50_000.0,
        slot_notional_usd=10_000.0,
        min_persistence_ticks=1,
        enable_extended=False,
        use_hl_maker_fee=True,
        use_ewma_entry_gate=False,
        default_expected_half_life_hours=72.0,
    )
    cd_cfg = h.build_config_if_supported(
        cdp.CexDexPaperConfig,
        starting_capital_usd=50_000.0,
        slot_notional_usd=10_000.0,
        min_persistence_ticks=1,
        use_maker_fees=True,
        use_hl_maker_fee=True,
        use_ewma_entry_gate=False,
        default_expected_half_life_hours=72.0,
    )
    h3_cfg = h.build_config_if_supported(
        h3p.Hip3PaperConfig,
        starting_capital_usd=50_000.0,
        slot_notional_usd=10_000.0,
        min_clean_streak=1,
        block_off_hours_entries=False,
        use_taker_fees=False,
        default_expected_half_life_hours=72.0,
    )
    sa_cfg = h.build_config_if_supported(
        sa.StatArbPaperConfig,
        starting_capital_usd=50_000.0,
        slot_notional_usd=10_000.0,
        enable_treasury_auto_sweep=True,
    )

    # Tick 1: sub-threshold signals -> 0 open positions across all 5 sleeves
    spa.run_spot_perp_paper_tick(
        state_dir=e2e_sleeve_dirs["hl_spot_perp_paper"],
        cfg=sp_cfg,
        now_ms=t0,
        markets=[h.make_spot_perp_market("ETH", funding_apr_pct=2.0)],
        book_fetcher=e2e_book_fetcher,
        hlp_summary=(8.0, 100_000_000.0),
    )
    xdp.run_cross_dex_paper_tick(
        None,  # type: ignore[arg-type]
        state_dir=e2e_sleeve_dirs["hl_cross_dex_paper"],
        cfg=xd_cfg,
        now_ms=t0,
        hl_quotes={"ETH": h.make_dex_quote("hyperliquid", "ETH", mark_px=2500.0, funding_apr_pct=10.0)},
        lighter_quotes={"ETH": h.make_dex_quote("lighter", "ETH", mark_px=2500.0, funding_apr_pct=5.0)},
        extended_quotes={},
        book_fetcher=e2e_book_fetcher,
    )
    cdp.run_cex_dex_paper_tick(
        state_dir=e2e_sleeve_dirs["hl_cex_dex_paper"],
        cfg=cd_cfg,
        now_ms=t0,
        hl_quotes={"ETH": h.make_dex_quote("hyperliquid", "ETH", mark_px=2500.0, funding_apr_pct=8.0)},
        cex_quotes_by_venue={"binance": {"ETH": h.make_dex_quote("binance", "ETH", raw_symbol="ETHUSDT", mark_px=2500.0, funding_apr_pct=4.0)}},
        book_fetcher=e2e_book_fetcher,
    )
    nvda_weak_s, nvda_weak_l = h.make_hip3_market_pair("NVDA", short_apr_pct=8.0, long_apr_pct=5.0, growth_mode=True)
    h3p.run_hip3_paper_tick(
        state_dir=e2e_sleeve_dirs["hl_hip3_paper"],
        cfg=h3_cfg,
        now_ms=t0,
        markets=[nvda_weak_s, nvda_weak_l],
        book_fetcher=e2e_book_fetcher,
    )
    c_flat_a, c_flat_b = h.make_cointegrated_candles(n_bars=90, shock_z=0.3, seed=5)
    sa.run_stat_arb_paper_tick(
        state_dir=e2e_sleeve_dirs["hl_stat_arb_paper"],
        cfg=sa_cfg,
        now_ms=t0,
        pairs=(("ETH", "BTC"),),
        candle_closes={"ETH": c_flat_a, "BTC": c_flat_b},
        live_marks={"ETH": c_flat_a[-1], "BTC": c_flat_b[-1]},
        funding_rates_h={"ETH": 0.0, "BTC": 0.0},
    )

    sleeve_dirs = (
        e2e_sleeve_dirs["hl_spot_perp_paper"],
        e2e_sleeve_dirs["hl_cross_dex_paper"],
        e2e_sleeve_dirs["hl_cex_dex_paper"],
        e2e_sleeve_dirs["hl_hip3_paper"],
        e2e_sleeve_dirs["hl_stat_arb_paper"],
    )
    for sd in sleeve_dirs:
        st = h.read_state_json(sd / "state.json")
        assert len(st["positions"]) == 0
        if "in_centralized_treasury" in st:
            assert st["in_centralized_treasury"] is True
            assert st["swept_treasury_usd"] > 0.0

    sweep_probe = ap.compute_treasury_auto_sweep(50_000.0, 0.0, 0)
    assert sweep_probe.in_centralized_treasury is True
    assert sweep_probe.swept_treasury_usd == pytest.approx(50_000.0)
    assert sweep_probe.free_cash_usd == pytest.approx(0.0)

    # Tick 2 (+1h): Autopilot aggregation with zero double-counting
    ap_res = ap.run_autopilot_tick(
        data_root=e2e_data_root,
        cfg=ap.AutopilotConfig(
            starting_capital_usd=250_000.0,
            enable_idle_sleeve_hlp_sweep=True,
            enable_idle_sleeve_lending_sweep=True,
            sweep_all_idle_cash=True,
            max_idle_reserve_weight=0.80,
            rebalance_cost_bps=0.0,
            cta_turnover_cost_bps=0.0,
            mgmt_fee_annual_pct=0.0,
            perf_fee_pct=0.0,
        ),
        now_ms=t0 + 3_600_000,
        daily_closes=e2e_daily_closes,
    )
    assert ap_res["state"]["gross_equity_usd"] == pytest.approx(250_000.0, abs=1.0)
    assert 0.08 - 1e-4 <= ap_res["state"]["target_weights"]["hlp_savings_reserve"] <= 0.10 + 1e-4
    assert ap_res["state"]["treasury_pool"]["master_tier0_reserve_usd"] >= 0.0

    # Tick 3 (+5h): Qualifying signals across all 5 sleeves trigger capital pullback
    t3 = t0 + 5 * 3_600_000
    spa.run_spot_perp_paper_tick(
        state_dir=e2e_sleeve_dirs["hl_spot_perp_paper"],
        cfg=sp_cfg,
        now_ms=t3,
        markets=[h.make_spot_perp_market("ETH", funding_apr_pct=45.0)],
        book_fetcher=e2e_book_fetcher,
        hlp_summary=(8.0, 100_000_000.0),
    )
    xdp.run_cross_dex_paper_tick(
        None,  # type: ignore[arg-type]
        state_dir=e2e_sleeve_dirs["hl_cross_dex_paper"],
        cfg=xd_cfg,
        now_ms=t3,
        hl_quotes={"ETH": h.make_dex_quote("hyperliquid", "ETH", mark_px=2500.0, funding_apr_pct=75.0)},
        lighter_quotes={"ETH": h.make_dex_quote("lighter", "ETH", mark_px=2500.0, funding_apr_pct=5.0)},
        extended_quotes={},
        book_fetcher=e2e_book_fetcher,
    )
    cdp.run_cex_dex_paper_tick(
        state_dir=e2e_sleeve_dirs["hl_cex_dex_paper"],
        cfg=cd_cfg,
        now_ms=t3,
        hl_quotes={"ETH": h.make_dex_quote("hyperliquid", "ETH", mark_px=2500.0, funding_apr_pct=144.0)},
        cex_quotes_by_venue={"binance": {"ETH": h.make_dex_quote("binance", "ETH", raw_symbol="ETHUSDT", mark_px=2500.0, funding_apr_pct=4.0)}},
        book_fetcher=e2e_book_fetcher,
    )
    nvda_s, nvda_l = h.make_hip3_market_pair("NVDA", short_apr_pct=55.0, long_apr_pct=5.0, growth_mode=True)
    h3p.run_hip3_paper_tick(
        state_dir=e2e_sleeve_dirs["hl_hip3_paper"],
        cfg=h3_cfg,
        now_ms=t3,
        markets=[nvda_s, nvda_l],
        book_fetcher=e2e_book_fetcher,
    )
    c_open_a, c_open_b = h.make_cointegrated_candles(n_bars=90, shock_z=2.3, seed=5)
    sa.run_stat_arb_paper_tick(
        state_dir=e2e_sleeve_dirs["hl_stat_arb_paper"],
        cfg=sa_cfg,
        now_ms=t3,
        pairs=(("ETH", "BTC"),),
        candle_closes={"ETH": c_open_a, "BTC": c_open_b},
        live_marks={"ETH": c_open_a[-1], "BTC": c_open_b[-1]},
        funding_rates_h={"ETH": 0.0, "BTC": 0.0},
    )

    for sd in sleeve_dirs:
        st_after = h.read_state_json(sd / "state.json")
        assert len(st_after["positions"]) >= 1, f"Expected pullback open position in {sd.name}"
        if "in_centralized_treasury" in st_after:
            assert st_after["in_centralized_treasury"] is False


# ===========================================================================
# Scenario 4 — Boros fixed-rate lock lifecycle through expiry CLI settlement
# ===========================================================================


def test_tier4_s4_boros_ttm_gate_hysteresis_and_expiry_settlement(
    e2e_sleeve_dirs: dict[str, Path],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Scenario 4 (F5, F7, F11): Boros spread/TTM qualification -> floating rate spike hold -> CLI expiry settlement."""
    t_end = _wall_clock_anchor_15_utc()
    t0 = t_end - 4 * 86_400_000
    b_dir = e2e_sleeve_dirs["hl_boros_paper"]
    cfg = h.build_config_if_supported(
        bp.BorosPaperConfig,
        max_slots=4,
        slot_notional_usd=5_000.0,
        min_days_to_maturity=7.0,
        min_spread_apr_pct=4.0,
        max_breakeven_ttm_ratio=0.25,
        hold_to_maturity=True,
        exit_edge_apr_pct=-2.0,
    )

    # Tick 1:
    # - 201 (90d, 3.8% spread >= 3.52% hurdle, breakeven 18.25d <= 22.5d) rejected ONLY by min_spread_apr_pct=4.0
    # - 203 (28d, 5.0% spread >= 4.0% & 2.852% hurdle, breakeven=13.87d > 0.25*28d=7.0d) rejected ONLY by max_breakeven_ttm_ratio=0.25
    # - 202 (28d, 18.0% spread >= 4.0%, breakeven=3.85d <= 7.0d) qualifies
    m201 = h.make_boros_market(201, days_to_maturity=90.0, best_bid_apr_pct=11.8, best_ask_apr_pct=12.3, floating_apr_pct=8.0)
    m203 = h.make_boros_market(203, days_to_maturity=28.0, best_bid_apr_pct=13.0, best_ask_apr_pct=13.5, floating_apr_pct=8.0)
    m202 = h.make_boros_market(202, days_to_maturity=28.0, best_bid_apr_pct=26.0, best_ask_apr_pct=26.5, floating_apr_pct=8.0)
    r1 = bp.run_boros_paper_tick(state_dir=b_dir, cfg=cfg, now_ms=t0, snapshot=h.make_boros_snapshot([m201, m203, m202], observed_at_ms=t0))
    assert list(r1["state"]["positions"].keys()) == ["202"]

    # Ticks 2-4 (+24h each so NAV guard never triggers): floating spikes to 30-32% (-4% / -6% edge < -2.0% exit_edge_apr_pct)
    # across 3 ticks while TTM > exit_days_to_maturity -> STILL HELD until maturity when hold_to_maturity=True
    for step_idx, (ttm, flt) in enumerate(((20.0, 30.0), (10.0, 32.0), (2.0, 30.0)), start=1):
        ts = t0 + step_idx * 86_400_000
        m_step = h.make_boros_market(202, days_to_maturity=ttm, best_bid_apr_pct=26.0, best_ask_apr_pct=26.5, floating_apr_pct=flt, is_actionable=False)
        r_step = bp.run_boros_paper_tick(state_dir=b_dir, cfg=cfg, now_ms=ts, snapshot=h.make_boros_snapshot([m_step], observed_at_ms=ts))
        assert "202" in r_step["state"]["positions"]
        assert r_step["state"]["closed_trades_count"] == 0

    assert r_step["state"]["positions"]["202"]["hours_held"] >= 72.0

    # Final wall-clock CLI tick: Market 202 matures at TTM=0.0
    m_mat = h.make_boros_market(202, days_to_maturity=0.0, best_bid_apr_pct=26.0, best_ask_apr_pct=26.5, floating_apr_pct=25.0, is_actionable=False)
    snap_path = tmp_path / "boros_mature_snapshot.json"
    h.write_state_json(snap_path, h.make_boros_snapshot([m_mat], observed_at_ms=int(time.time() * 1000)).to_dict())

    monkeypatch.setattr("hl_quant.apps.boros.floating._fetch_hl_settled_funding_events", lambda *_a, **_kw: None)  # the CLI has a live client
    cli_res = h.invoke_script_app(
        "run_hl_boros_paper_tick",
        ["--state-dir", str(b_dir), "--snapshot-path", str(snap_path)],
        monkeypatch=monkeypatch,
        root_dir=tmp_path / "cli_boros",
    )
    assert cli_res.exit_code == 0, cli_res.output
    final_st = h.read_state_json(b_dir / "state.json")
    assert final_st["positions"] == {}
    assert final_st["closed_trades_count"] >= 1
    assert (b_dir / "report.md").is_file()
    trades_df = pd.read_parquet(b_dir / "trades.parquet")
    close_rows = trades_df[trades_df["action"] == "CLOSE"]
    assert not close_rows.empty
    assert close_rows.iloc[-1]["reason"] == "maturity_settlement"
    assert float(close_rows.iloc[-1]["cost_usd"]) == pytest.approx(0.0)


# ===========================================================================
# Scenario 5 — HIP-3 oracle divergence exemptions & Growth Mode A-S MM
# ===========================================================================


def test_tier4_s5_hip3_oracle_div_exemptions_and_growth_mode_mm(
    e2e_sleeve_dirs: dict[str, Path],
    e2e_base_now_ms: int,
) -> None:
    """Scenario 5 (F6, F7, F8, F11, F20): >5 bps blocks NVDA while exempt SKHX/AAOI/UNITREE/TTWO trade + Growth Mode MM."""
    syms = ("NVDA", "SKHX", "AAOI", "UNITREE", "TTWO")
    bf = h.make_book_fetcher(
        {
            f"{dex}:{sym}": h.make_l2_book(120.0, spread_bps=2.0)
            for sym in syms
            for dex in ("xyz", "io")
        }
    )
    mkts_open: list[Any] = []
    for sym in syms:
        s_apr = 60.0 if sym == "NVDA" else 55.0
        sm, lm = h.make_hip3_market_pair(sym, oracle_div_bps=8.0, short_apr_pct=s_apr, long_apr_pct=5.0, growth_mode=True)
        mkts_open.extend([sm, lm])

    cfg = h.build_config_if_supported(
        h3p.Hip3PaperConfig,
        max_slots=5,
        min_clean_streak=2,
        min_streak_spacing_hours=3.5,
        block_off_hours_entries=False,
        require_growth_mode=True,
        use_taker_fees=False,
        max_median_oracle_div_bps=5.0,
        default_expected_half_life_hours=72.0,
        payback_bleed_exit_cost_ratio=1.0,
        hard_flip_apr_pct=-40.0,
        emergency_flip_apr_pct=-40.0,
        hard_flip_confirm_ticks=1,
        min_hold_hours_before_soft_exit=12.0,
    )
    h3_dir = e2e_sleeve_dirs["hl_hip3_paper"]
    h3p.run_hip3_paper_tick(state_dir=h3_dir, cfg=cfg, now_ms=e2e_base_now_ms, markets=mkts_open, book_fetcher=bf)
    r2 = h3p.run_hip3_paper_tick(state_dir=h3_dir, cfg=cfg, now_ms=e2e_base_now_ms + 4 * 3_600_000, markets=mkts_open, book_fetcher=bf)
    pos2 = r2["state"]["positions"]
    assert "NVDA" not in pos2
    for exempt_sym in ("SKHX", "AAOI", "UNITREE", "TTWO"):
        assert exempt_sym in pos2
        assert pos2[exempt_sym]["both_growth_mode"] is True

    # Tick 3 (+8h): mild -3% APR dip -> positions held under hysteresis
    mkts_dip: list[Any] = []
    for sym in ("SKHX", "AAOI", "UNITREE", "TTWO"):
        sm, lm = h.make_hip3_market_pair(sym, oracle_div_bps=8.0, short_apr_pct=-2.0, long_apr_pct=1.0, growth_mode=True)
        mkts_dip.extend([sm, lm])
    r3 = h3p.run_hip3_paper_tick(state_dir=h3_dir, cfg=cfg, now_ms=e2e_base_now_ms + 8 * 3_600_000, markets=mkts_dip, book_fetcher=bf)
    assert "SKHX" in r3["state"]["positions"]

    # F20: Growth Mode A-S MM quotes xyz:NVDA at 0.30 bps while excluding compressed BTC
    rt_params = mm.ASParams.retargeted_hip3_growth()
    assert rt_params.effective_maker_fee_bps() == pytest.approx(0.30)
    dec_nvda = mm.compute_as_quotes(
        h.make_as_l2_snapshot("xyz:NVDA", mid_px=120.0, spread_bps=7.0),
        h.make_asset_spec("xyz:NVDA", sz_decimals=2, max_leverage=10, growth_mode=True),
        inventory_sz=0.0,
        sigma_tau_bps=10.0,
        params=rt_params,
    )
    assert dec_nvda.halt_reason is None
    dec_btc = mm.compute_as_quotes(
        h.make_as_l2_snapshot("BTC", mid_px=80_000.0, spread_bps=1.5),
        h.make_asset_spec("BTC", sz_decimals=4, max_leverage=25, growth_mode=False),
        inventory_sz=0.0,
        sigma_tau_bps=8.0,
        params=rt_params,
    )
    assert dec_btc.halt_reason is not None and dec_btc.halt_reason.startswith("compressed_major_excluded:BTC:")


# ===========================================================================
# Scenario 6 — Cross-DEX & CEX-DEX carry multi-tick lifecycle
# ===========================================================================


def test_tier4_s6_cross_dex_and_cex_dex_carry_lifecycle(
    e2e_sleeve_dirs: dict[str, Path],
    e2e_book_fetcher,
    e2e_base_now_ms: int,
    tmp_path: Path,
) -> None:
    """Scenario 6 (F4, F7, F8, F9, F11, F20): Entry APR/BE gates -> ALO entry -> mild dip hold -> hard-flip exit."""
    xd_dir = e2e_sleeve_dirs["hl_cross_dex_paper"]
    cd_dir = e2e_sleeve_dirs["hl_cex_dex_paper"]
    xd_cfg = h.build_config_if_supported(
        xdp.CrossDexPaperConfig,
        entry_apr_pct=22.0,
        max_breakeven_hours=24.0,
        max_breakeven_hours_maker=24.0,
        min_persistence_ticks=2,
        min_streak_spacing_hours=3.5,
        enable_extended=False,
        use_hl_maker_fee=True,
        use_ewma_entry_gate=False,
        default_expected_half_life_hours=72.0,
        payback_bleed_exit_cost_ratio=1.0,
        hard_flip_apr_pct=-40.0,
        emergency_flip_apr_pct=-55.0,
        hard_flip_confirm_ticks=1,
        min_hold_hours_before_soft_exit=12.0,
    )
    cd_cfg = h.build_config_if_supported(
        cdp.CexDexPaperConfig,
        entry_apr_pct=22.0,
        max_payback_hours=24.0,
        max_payback_hours_maker=24.0,
        min_persistence_ticks=2,
        min_streak_spacing_hours=3.5,
        use_maker_fees=True,
        use_hl_maker_fee=True,
        use_ewma_entry_gate=False,
        default_expected_half_life_hours=72.0,
        payback_bleed_exit_cost_ratio=1.0,
        hard_flip_apr_pct=-40.0,
        emergency_flip_apr_pct=-55.0,
        hard_flip_confirm_ticks=1,
        min_hold_hours_before_soft_exit=12.0,
    )

    # Tick 1 (t0): weak 12% spread (< 22% gate) -> 0 positions
    r_xd1 = xdp.run_cross_dex_paper_tick(
        None,  # type: ignore[arg-type]
        state_dir=xd_dir,
        cfg=xd_cfg,
        now_ms=e2e_base_now_ms,
        hl_quotes={"ETH": h.make_dex_quote("hyperliquid", "ETH", mark_px=2500.0, funding_apr_pct=14.0)},
        lighter_quotes={"ETH": h.make_dex_quote("lighter", "ETH", mark_px=2500.0, funding_apr_pct=2.0)},
        extended_quotes={},
        book_fetcher=e2e_book_fetcher,
    )
    r_cd1 = cdp.run_cex_dex_paper_tick(
        state_dir=cd_dir,
        cfg=cd_cfg,
        now_ms=e2e_base_now_ms,
        hl_quotes={"ETH": h.make_dex_quote("hyperliquid", "ETH", mark_px=2500.0, funding_apr_pct=14.0)},
        cex_quotes_by_venue={"binance": {"ETH": h.make_dex_quote("binance", "ETH", raw_symbol="ETHUSDT", mark_px=2500.0, funding_apr_pct=2.0)}},
        book_fetcher=e2e_book_fetcher,
    )
    assert r_xd1["state"]["positions"] == {}
    assert r_cd1["state"]["positions"] == {}

    # Wide-L2 long-breakeven probe (> 24h maker) also rejected
    wide_bf = h.make_book_fetcher({"ETH": h.make_l2_book(2500.0, spread_bps=40.0)})
    r_wide = xdp.run_cross_dex_paper_tick(
        None,  # type: ignore[arg-type]
        state_dir=tmp_path / "wide_xd",
        cfg=h.build_config_if_supported(xdp.CrossDexPaperConfig, min_persistence_ticks=1, enable_extended=False, max_breakeven_hours_maker=24.0),
        now_ms=e2e_base_now_ms,
        hl_quotes={"ETH": h.make_dex_quote("hyperliquid", "ETH", mark_px=2500.0, funding_apr_pct=45.0)},
        lighter_quotes={"ETH": h.make_dex_quote("lighter", "ETH", mark_px=2500.0, funding_apr_pct=5.0)},
        extended_quotes={},
        book_fetcher=wide_bf,
    )
    assert r_wide["state"]["positions"] == {}

    # Verify passive ALO leg helper (F11 / F20)
    q_alo = mm.compute_passive_execution_quote("ETH", "short", l2_book=e2e_book_fetcher("ETH"), notional_usd=5_000.0)
    assert q_alo.tif == "Alo" and q_alo.post_only_safe is True and q_alo.limit_px > q_alo.best_bid

    # Tick 2-3 (+4h, +8h): strong spreads -> persistence=2 opens ETH in both sleeves
    for step_h in (4, 8):
        ts = e2e_base_now_ms + step_h * 3_600_000
        r_xd_o = xdp.run_cross_dex_paper_tick(
            None,  # type: ignore[arg-type]
            state_dir=xd_dir,
            cfg=xd_cfg,
            now_ms=ts,
            hl_quotes={"ETH": h.make_dex_quote("hyperliquid", "ETH", mark_px=2500.0, funding_apr_pct=75.0)},
            lighter_quotes={"ETH": h.make_dex_quote("lighter", "ETH", mark_px=2500.0, funding_apr_pct=5.0)},
            extended_quotes={},
            book_fetcher=e2e_book_fetcher,
        )
        r_cd_o = cdp.run_cex_dex_paper_tick(
            state_dir=cd_dir,
            cfg=cd_cfg,
            now_ms=ts,
            hl_quotes={"ETH": h.make_dex_quote("hyperliquid", "ETH", mark_px=2500.0, funding_apr_pct=144.0)},
            cex_quotes_by_venue={"binance": {"ETH": h.make_dex_quote("binance", "ETH", raw_symbol="ETHUSDT", mark_px=2500.0, funding_apr_pct=4.0)}},
            book_fetcher=e2e_book_fetcher,
        )
    assert "ETH" in r_xd_o["state"]["positions"]
    assert "ETH" in r_cd_o["state"]["positions"]

    # Tick 4 (+16h): positive carry accrues fees -> payback_achieved=True
    t_acc = e2e_base_now_ms + 16 * 3_600_000
    r_xd_acc = xdp.run_cross_dex_paper_tick(
        None,  # type: ignore[arg-type]
        state_dir=xd_dir,
        cfg=xd_cfg,
        now_ms=t_acc,
        hl_quotes={"ETH": h.make_dex_quote("hyperliquid", "ETH", mark_px=2500.0, funding_apr_pct=75.0)},
        lighter_quotes={"ETH": h.make_dex_quote("lighter", "ETH", mark_px=2500.0, funding_apr_pct=5.0)},
        extended_quotes={},
        book_fetcher=e2e_book_fetcher,
    )
    r_cd_acc = cdp.run_cex_dex_paper_tick(
        state_dir=cd_dir,
        cfg=cd_cfg,
        now_ms=t_acc,
        hl_quotes={"ETH": h.make_dex_quote("hyperliquid", "ETH", mark_px=2500.0, funding_apr_pct=144.0)},
        cex_quotes_by_venue={"binance": {"ETH": h.make_dex_quote("binance", "ETH", raw_symbol="ETHUSDT", mark_px=2500.0, funding_apr_pct=4.0)}},
        book_fetcher=e2e_book_fetcher,
    )
    assert r_xd_acc["state"]["positions"]["ETH"]["payback_achieved"] is True
    assert r_cd_acc["state"]["positions"]["ETH"]["payback_achieved"] is True

    # Ticks 5-6 (+20h, +24h; >= 12h held): dip spread to -7.0% (< exit_apr_pct=-5.0% across 2 spaced ticks)
    # while EWMA stays > -18% and holding bleed < exit_cost -> held ONLY because require_cost_or_ewma_for_soft_exit=True
    for dip_h in (20, 24):
        t_dip = e2e_base_now_ms + dip_h * 3_600_000
        r_xd_d = xdp.run_cross_dex_paper_tick(
            None,  # type: ignore[arg-type]
            state_dir=xd_dir,
            cfg=xd_cfg,
            now_ms=t_dip,
            hl_quotes={"ETH": h.make_dex_quote("hyperliquid", "ETH", mark_px=2500.0, funding_apr_pct=-2.0)},
            lighter_quotes={"ETH": h.make_dex_quote("lighter", "ETH", mark_px=2500.0, funding_apr_pct=5.0)},
            extended_quotes={},
            book_fetcher=e2e_book_fetcher,
        )
        r_cd_d = cdp.run_cex_dex_paper_tick(
            state_dir=cd_dir,
            cfg=cd_cfg,
            now_ms=t_dip,
            hl_quotes={"ETH": h.make_dex_quote("hyperliquid", "ETH", mark_px=2500.0, funding_apr_pct=-2.0)},
            cex_quotes_by_venue={"binance": {"ETH": h.make_dex_quote("binance", "ETH", raw_symbol="ETHUSDT", mark_px=2500.0, funding_apr_pct=5.0)}},
            book_fetcher=e2e_book_fetcher,
        )
        assert "ETH" in r_xd_d["state"]["positions"]
        assert "ETH" in r_cd_d["state"]["positions"]

    # Tick 7 (+28h): hard flip (-60% spread) -> closes cleanly (exit_only=True prevents immediate reverse re-entry)
    ts_flip = e2e_base_now_ms + 28 * 3_600_000
    r_xd_x = xdp.run_cross_dex_paper_tick(
        None,  # type: ignore[arg-type]
        state_dir=xd_dir,
        cfg=xd_cfg,
        now_ms=ts_flip,
        hl_quotes={"ETH": h.make_dex_quote("hyperliquid", "ETH", mark_px=2500.0, funding_apr_pct=-55.0)},
        lighter_quotes={"ETH": h.make_dex_quote("lighter", "ETH", mark_px=2500.0, funding_apr_pct=5.0)},
        extended_quotes={},
        book_fetcher=e2e_book_fetcher,
        exit_only=True,
    )
    r_cd_x = cdp.run_cex_dex_paper_tick(
        state_dir=cd_dir,
        cfg=cd_cfg,
        now_ms=ts_flip,
        hl_quotes={"ETH": h.make_dex_quote("hyperliquid", "ETH", mark_px=2500.0, funding_apr_pct=-55.0)},
        cex_quotes_by_venue={"binance": {"ETH": h.make_dex_quote("binance", "ETH", raw_symbol="ETHUSDT", mark_px=2500.0, funding_apr_pct=5.0)}},
        book_fetcher=e2e_book_fetcher,
        exit_only=True,
    )
    assert r_xd_x["state"]["positions"] == {}
    assert r_cd_x["state"]["positions"] == {}
    assert r_xd_x["state"]["closed_pairs_count"] == 1
    assert r_cd_x["state"]["closed_pairs_count"] == 1


# ===========================================================================
# Scenario 7 — Spot+Perp positive carry, 3.5x-4.0x leverage, margin top-up & yield collateral
# ===========================================================================


def test_tier4_s7_spot_perp_positive_carry_leverage_topup_yield_collateral(
    e2e_sleeve_dirs: dict[str, Path],
    e2e_base_now_ms: int,
) -> None:
    """Scenario 7 (F4, F10, F11, F14, F15, F16): Pre-settlement block -> hurdle -> 3.5x kHYPE/UETH -> rally margin top-up."""
    sp_dir = e2e_sleeve_dirs["hl_spot_perp_paper"]
    bf = h.make_book_fetcher(
        {
            "ETH": h.make_l2_book(2500.0, spread_bps=2.0),
            "@151": h.make_l2_book(2500.0, spread_bps=2.0),
            "HYPE": h.make_l2_book(20.0, spread_bps=2.0),
            "@107": h.make_l2_book(20.0, spread_bps=2.0),
            "SOL": h.make_l2_book(150.0, spread_bps=2.0),
            "@156": h.make_l2_book(150.0, spread_bps=2.0),
        }
    )

    # Tick 1 (:45 UTC = 15 min before :00): blocked by pre-settlement EWMA gate without confirmed EWMA
    t_pre = e2e_base_now_ms + 30 * 60_000
    pre_cfg = h.build_config_if_supported(
        spa.SpotPerpPaperConfig,
        min_clean_streak=1,
        enforce_settlement_window=True,
        enforce_pre_settlement_ewma_filter=True,
        pre_settlement_block_minutes=45,
        use_tier_based_leverage=True,
        large_cap_perp_leverage=3.5,
        enable_yield_bearing_collateral=True,
        default_lst_collateral_apr_pct=3.5,
        require_hlp_hurdle=True,
        tier0_lending_apr_pct=5.79,
        min_roe_excess_over_reserve_apr_pct=1.0,
        auto_top_up_margin=True,
        enable_treasury_auto_sweep=True,
    )
    mkts_open = [
        h.make_spot_perp_market("SOL", spot_mid_px=150.0, perp_mark_px=150.05, perp_oracle_px=150.0, funding_apr_pct=7.0),
        h.make_spot_perp_market("HYPE", spot_token="kHYPE", spot_pair="@107", spot_mid_px=20.0, perp_mark_px=20.01, perp_oracle_px=20.0, funding_apr_pct=36.0),
        h.make_spot_perp_market("ETH", spot_token="UETH", spot_pair="@151", spot_mid_px=2500.0, perp_mark_px=2501.0, perp_oracle_px=2500.0, funding_apr_pct=32.0),
    ]
    r_pre = spa.run_spot_perp_paper_tick(state_dir=sp_dir, cfg=pre_cfg, now_ms=t_pre, markets=mkts_open, book_fetcher=bf, hlp_summary=(6.0, 100_000_000.0))
    assert r_pre["state"]["positions"] == {}

    # Tick 2 (:15 UTC = +1h from e2e_base_now_ms): SOL fails capital hurdle, HYPE & ETH open at 3.5x-4.0x
    t_clean = e2e_base_now_ms + 3_600_000
    r_open = spa.run_spot_perp_paper_tick(state_dir=sp_dir, cfg=pre_cfg, now_ms=t_clean, markets=mkts_open, book_fetcher=bf, hlp_summary=(6.0, 100_000_000.0))
    pos_open = r_open["state"]["positions"]
    assert "SOL" not in pos_open
    assert "HYPE" in pos_open and "ETH" in pos_open
    assert 3.3 <= pos_open["HYPE"]["effective_perp_leverage"] <= 4.1
    assert 3.3 <= pos_open["ETH"]["effective_perp_leverage"] <= 4.1
    init_eth_margin = float(pos_open["ETH"]["perp_margin_usd"])

    # Ticks 3-4 (+4h, +8h): rally ETH +5% per tick (delta-neutral MTM keeps NAV jump small; short perp needs top-up)
    for step_idx, mult in enumerate((1.05, 1.1025), start=1):
        ts = t_clean + step_idx * 4 * 3_600_000
        eth_px = round(2500.0 * mult, 4)
        mkts_rally = [
            h.make_spot_perp_market("HYPE", spot_token="kHYPE", spot_pair="@107", spot_mid_px=20.0, perp_mark_px=20.01, perp_oracle_px=20.0, funding_apr_pct=36.0),
            h.make_spot_perp_market("ETH", spot_token="UETH", spot_pair="@151", spot_mid_px=eth_px, perp_mark_px=eth_px + 1.0, perp_oracle_px=eth_px, funding_apr_pct=32.0),
        ]
        bf_rally = h.make_book_fetcher(
            {
                "ETH": h.make_l2_book(eth_px, spread_bps=2.0),
                "@151": h.make_l2_book(eth_px, spread_bps=2.0),
                "HYPE": h.make_l2_book(20.0, spread_bps=2.0),
                "@107": h.make_l2_book(20.0, spread_bps=2.0),
            }
        )
        r_step = spa.run_spot_perp_paper_tick(state_dir=sp_dir, cfg=pre_cfg, now_ms=ts, markets=mkts_rally, book_fetcher=bf_rally, hlp_summary=(6.0, 100_000_000.0))

    st_fin = r_step["state"]
    assert "ETH" in st_fin["positions"]
    assert st_fin["positions"]["ETH"]["perp_margin_usd"] > init_eth_margin
    assert st_fin["positions"]["ETH"]["perp_liq_distance_pct"] >= 20.0
    assert st_fin["positions"]["HYPE"]["cum_collateral_yield_usd"] > 0.0
    assert st_fin["positions"]["ETH"]["cum_collateral_yield_usd"] > 0.0


# ===========================================================================
# Scenario 8 — Spot+Perp funding flip: forward -> hysteresis hold -> reverse carry
# ===========================================================================


def test_tier4_s8_spot_perp_funding_flip_to_reverse_carry(
    e2e_sleeve_dirs: dict[str, Path],
    e2e_book_fetcher,
    e2e_base_now_ms: int,
) -> None:
    """Scenario 8 (F7, F10, F14, F17): Forward carry -> mild -4% dip hold -> sustained flip -> Reverse Carry."""
    sp_dir = e2e_sleeve_dirs["hl_spot_perp_paper"]
    cfg = h.build_config_if_supported(
        spa.SpotPerpPaperConfig,
        min_clean_streak=1,
        enforce_settlement_window=False,
        enable_reverse_carry=True,
        default_spot_borrow_apr_pct=5.0,
        min_hold_hours_before_soft_exit=16.0,
        hard_flip_apr_pct=-15.0,
        emergency_flip_apr_pct=-40.0,
        hard_flip_confirm_ticks=2,
        min_streak_spacing_hours=0.5,
    )

    # Tick 1 (t0): +34% APR -> open forward carry
    r1 = spa.run_spot_perp_paper_tick(
        state_dir=sp_dir,
        cfg=cfg,
        now_ms=e2e_base_now_ms,
        markets=[h.make_spot_perp_market("ETH", funding_apr_pct=34.0)],
        book_fetcher=e2e_book_fetcher,
        hlp_summary=(8.0, 100_000_000.0),
    )
    assert r1["state"]["positions"]["ETH"]["direction"] == "forward"

    # Tick 2 (+20h): mild -4.0% dip -> held under asymmetric exit hysteresis
    r2 = spa.run_spot_perp_paper_tick(
        state_dir=sp_dir,
        cfg=cfg,
        now_ms=e2e_base_now_ms + 20 * 3_600_000,
        markets=[h.make_spot_perp_market("ETH", funding_apr_pct=-4.0)],
        book_fetcher=e2e_book_fetcher,
        hlp_summary=(8.0, 100_000_000.0),
    )
    assert r2["state"]["positions"]["ETH"]["direction"] == "forward"

    # Ticks 3-4 (+24h, +28h): sustained -45% APR -> forward closes
    spa.run_spot_perp_paper_tick(
        state_dir=sp_dir,
        cfg=cfg,
        now_ms=e2e_base_now_ms + 24 * 3_600_000,
        markets=[h.make_spot_perp_market("ETH", funding_apr_pct=-45.0)],
        book_fetcher=e2e_book_fetcher,
        hlp_summary=(8.0, 100_000_000.0),
    )
    r4 = spa.run_spot_perp_paper_tick(
        state_dir=sp_dir,
        cfg=cfg,
        now_ms=e2e_base_now_ms + 28 * 3_600_000,
        markets=[h.make_spot_perp_market("ETH", funding_apr_pct=-45.0)],
        book_fetcher=e2e_book_fetcher,
        hlp_summary=(8.0, 100_000_000.0),
    )
    assert r4["state"]["closed_positions_count"] >= 1

    # Ticks 5-6 (+32h, +36h): sustained -35% APR -> reverse carry opens & accrues positive funding + borrow cost
    r5 = spa.run_spot_perp_paper_tick(
        state_dir=sp_dir,
        cfg=cfg,
        now_ms=e2e_base_now_ms + 32 * 3_600_000,
        markets=[h.make_spot_perp_market("ETH", funding_apr_pct=-35.0)],
        book_fetcher=e2e_book_fetcher,
        hlp_summary=(8.0, 100_000_000.0),
    )
    assert r5["state"]["positions"]["ETH"]["direction"] == "reverse"
    w_rev = te.spot_perp_state_to_target_weights(sp_dir / "state.json")
    assert w_rev["ETH"] > 0.0

    r6 = spa.run_spot_perp_paper_tick(
        state_dir=sp_dir,
        cfg=cfg,
        now_ms=e2e_base_now_ms + 36 * 3_600_000,
        markets=[h.make_spot_perp_market("ETH", funding_apr_pct=-35.0)],
        book_fetcher=e2e_book_fetcher,
        hlp_summary=(8.0, 100_000_000.0),
    )
    pos6 = r6["state"]["positions"]["ETH"]
    assert pos6["cum_borrow_usd"] > 0.0
    assert pos6["cum_funding_usd"] > r5["state"]["positions"]["ETH"]["cum_funding_usd"]


# ===========================================================================
# Scenario 9 — Stat-Arb to Testnet Executor CLI, -1.5% SL, whitelist & CB
# ===========================================================================


def test_tier4_s9_stat_arb_to_testnet_executor_cli_sl_whitelist_cb(
    e2e_data_root: Path,
    e2e_sleeve_dirs: dict[str, Path],
    e2e_base_now_ms: int,
    e2e_dry_run_adapter: te.DryRunAdapter,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Scenario 9 (F4, F12, F13, F20): Stat-Arb ALO -> Executor CLI dry-run -> -1.5% SL & whitelist -> coint break & CB."""
    sa_dir = e2e_sleeve_dirs["hl_stat_arb_paper"]
    sa_cfg = h.build_config_if_supported(
        sa.StatArbPaperConfig,
        stop_z=3.1,
        exit_z=0.15,
        use_alo_maker=True,
        enable_vol_scaled_sizing=True,
        enable_cointegration_break_exit=True,
        max_tick_nav_jump_pct=15.0,
    )
    c_a, c_b = h.make_cointegrated_candles(n_bars=90, shock_z=2.3, seed=7)
    r1 = sa.run_stat_arb_paper_tick(
        state_dir=sa_dir,
        cfg=sa_cfg,
        now_ms=e2e_base_now_ms,
        pairs=(("ETH", "BTC"),),
        candle_closes={"ETH": c_a, "BTC": c_b},
        live_marks={"ETH": c_a[-1], "BTC": c_b[-1]},
        funding_rates_h={"ETH": 0.0, "BTC": 0.0},
    )
    assert "ETH/BTC" in r1["state"]["positions"]

    dup = sa.run_stat_arb_paper_tick(
        state_dir=sa_dir,
        cfg=sa_cfg,
        now_ms=e2e_base_now_ms + 60_000,
        pairs=(("ETH", "BTC"),),
        candle_closes={"ETH": c_a, "BTC": c_b},
        live_marks={"ETH": c_a[-1], "BTC": c_b[-1]},
        funding_rates_h={"ETH": 0.0, "BTC": 0.0},
    )
    assert dup["status"] == "duplicate_hour_skipped"

    t2 = e2e_base_now_ms + 3_600_000
    r2 = sa.run_stat_arb_paper_tick(
        state_dir=sa_dir,
        cfg=sa_cfg,
        now_ms=t2,
        pairs=(("ETH", "BTC"),),
        candle_closes={"ETH": c_a, "BTC": c_b},
        live_marks={"ETH": c_a[-1], "BTC": c_b[-1]},
        funding_rates_h={"ETH": 0.0, "BTC": 0.0},
    )
    assert r2["status"] != "duplicate_hour_skipped"

    # Real Typer CLI run_hl_testnet_executor dry-run with offline MockTransport
    now_cli_ms = int(time.time() * 1000)
    orig_client_cls = httpx.Client

    def _tn_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8")) if request.content else {}
        rt = body.get("type")
        if rt == "meta":
            return httpx.Response(
                200,
                json={
                    "universe": [
                        {"name": "ETH", "szDecimals": 3, "maxLeverage": 25},
                        {"name": "BTC", "szDecimals": 4, "maxLeverage": 25},
                    ]
                },
            )
        if rt == "l2Book":
            coin = str(body.get("coin") or "ETH")
            mid = c_a[-1] if coin == "ETH" else c_b[-1]
            return httpx.Response(
                200,
                json={
                    "coin": coin,
                    "time": now_cli_ms,
                    "levels": [
                        [{"px": str(round(mid * 0.9998, 4)), "sz": "100", "n": 2}],
                        [{"px": str(round(mid * 1.0002, 4)), "sz": "100", "n": 2}],
                    ],
                },
            )
        if rt == "metaAndAssetCtxs":
            return httpx.Response(
                200,
                json=[
                    {
                        "universe": [
                            {"name": "ETH", "szDecimals": 3, "maxLeverage": 25},
                            {"name": "BTC", "szDecimals": 4, "maxLeverage": 25},
                        ]
                    },
                    [
                        {"markPx": str(c_a[-1]), "oraclePx": str(c_a[-1]), "funding": "0.0", "premium": "0.0", "openInterest": "60000000", "dayNtlVlm": "120000000"},
                        {"markPx": str(c_b[-1]), "oraclePx": str(c_b[-1]), "funding": "0.0", "premium": "0.0", "openInterest": "120000000", "dayNtlVlm": "240000000"},
                    ],
                ],
            )
        return httpx.Response(200, json={})

    monkeypatch.setattr(httpx, "Client", lambda *a, **kw: orig_client_cls(transport=httpx.MockTransport(_tn_handler), timeout=5.0))
    # The CLI enables the 59:30-00:30 UTC settlement ALO blackout (covered by its own tests in
    # test_yield_audit_p0_p2.py); pin it off so this routing test does not flake near the top of the hour.
    monkeypatch.setattr("hl_quant.hl_testnet_executor.is_funding_settlement_blackout", lambda *_a, **_k: False)
    cli_res = h.invoke_script_app(
        "run_hl_testnet_executor",
        [
            "--signal-source", "stat_arb",
            "--stat-arb-state-json", str(sa_dir / "state.json"),
            "--allow-coins", "BTC,ETH,SOL,HYPE",
            "--max-coin-unrealized-loss-pct-equity", "1.5",
            "--hwm-state", str(e2e_data_root / "hl_testnet_hwm.json"),
            "--mm-audit-log", str(e2e_data_root / "hl_mm_testnet" / "mm_audit.jsonl"),
            "--onchain-events-json", str(e2e_data_root / "hl_onchain_events" / "latest_snapshot.json"),
        ],
        monkeypatch=monkeypatch,
        root_dir=tmp_path / "cli_exec",
    )
    assert cli_res.exit_code == 0, cli_res.output
    payload = json.loads(cli_res.output)
    assert payload["testnet_url"] == te.TESTNET_API_URL
    assert payload["mode"] == "testnet_dry_run"
    assert payload["placed_count"] >= 2
    assert all(o["tif"] == "Alo" for o in payload["sample_orders"])

    # Whitelist rejection for THIN + -1.5% NAV per-coin SL flatten for ETH
    meta = {
        "ETH": h.make_asset_spec("ETH", sz_decimals=3),
        "THIN": h.make_asset_spec("THIN", sz_decimals=1),
    }
    bbo = h.make_testnet_bbo({"ETH": 2500.0, "THIN": 5.0}, observed_ms=t2)
    depths = {"ETH": (50_000.0, 50_000.0), "THIN": (50_000.0, 50_000.0)}
    ctxs = {
        "ETH": tr.AssetCtx(mark_px=2500.0, oracle_px=2500.0, funding_apr_pct=0.0, day_ntl_vlm_usd=100_000_000.0, open_interest_usd=50_000_000.0),
        "THIN": tr.AssetCtx(mark_px=5.0, oracle_px=5.0, funding_apr_pct=0.0, day_ntl_vlm_usd=100_000.0, open_interest_usd=500_000.0),
    }
    res_sl = te.execute_rebalance_cycle(
        h.make_account_snapshot(
            equity_usd=10_000.0,
            free_margin_usd=8_500.0,
            positions_sz={"ETH": 0.5},
            position_unrealized_pnl_usd={"ETH": -200.0},
            observed_at_ms=t2,
        ),
        {"ETH": 0.10, "THIN": 0.05},
        meta,
        bbo,
        e2e_dry_run_adapter,
        limits=te.RiskLimits(max_coin_unrealized_loss_pct_equity=1.5, min_entry_day_vol_usd=50_000_000.0),
        data_root=e2e_data_root,
        now_ms=t2,
        book_depth_usd=depths,
        asset_ctxs=ctxs,
    )
    assert "THIN" in res_sl["toxic_asset_blocked_coins"]
    assert "ETH" in res_sl["coin_stop_loss_triggered"]
    eth_close = [o for o in res_sl["orders"] if o["coin"] == "ETH"]
    assert eth_close and all(o["reduce_only"] is True and o["side"] == "sell" for o in eth_close)

    # Tick 3 (+2h): Cointegration break -> divergent candles exit ETH/BTC and fail fresh stationarity check
    div_a, div_b = h.make_divergent_candles(n_bars=90, seed=42)
    r3 = sa.run_stat_arb_paper_tick(
        state_dir=sa_dir,
        cfg=sa_cfg,
        now_ms=e2e_base_now_ms + 2 * 3_600_000,
        pairs=(("ETH", "BTC"),),
        candle_closes={"ETH": div_a, "BTC": div_b},
        live_marks={"ETH": div_a[-1], "BTC": div_b[-1]},
        funding_rates_h={"ETH": 0.0, "BTC": 0.0},
    )
    assert r3["state"]["positions"] == {}
    h.assert_testnet_hard_pinned()
    h.assert_circuit_breaker_latches(e2e_data_root, now_ms=e2e_base_now_ms)


# ===========================================================================
# Scenario 10 — HyperEVM Chain 999 fast RPC CLI + A-S MM v3 T-KAN retargeting CLI + STP
# ===========================================================================


def test_tier4_s10_hyperevm_rpc_scanner_and_as_mm_tkan_retargeting_cli(
    e2e_data_root: Path,
    e2e_sleeve_dirs: dict[str, Path],
    e2e_base_now_ms: int,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Scenario 10 (F13, F18, F20): HyperEVM fast RPC CLI + A-S MM replay CLI + T-KAN decay halt + STP."""
    # 1. HyperEVM Chain 999 Fast RPC Scanner via Typer CLI
    orig_client_cls = httpx.Client

    def _opaque_evm_client_factory(*_args: Any, **_kwargs: Any) -> httpx.Client:
        cur = httpx.Client
        httpx.Client = orig_client_cls  # type: ignore[misc]
        try:
            return h.make_hyperevm_rpc_client(
                rpc_latencies_ms={"https://fast.local/evm": 0.0, "https://slow.local/evm": 40.0},
            )
        finally:
            httpx.Client = cur  # type: ignore[misc]

    # Verify RPC racing directly
    probe_c = h.make_hyperevm_rpc_client(rpc_latencies_ms={"https://fast.local/evm": 0.0, "https://slow.local/evm": 40.0})
    try:
        win_url, win_lat = evm.resolve_hyperevm_rpc_url(
            probe_c,
            primary_url="https://slow.local/evm",
            candidate_urls=("https://slow.local/evm", "https://fast.local/evm"),
        )
        assert win_url == "https://fast.local/evm"
        assert win_lat < 100.0
    finally:
        probe_c.close()

    monkeypatch.setattr(httpx, "Client", _opaque_evm_client_factory)
    evm_out = e2e_sleeve_dirs["hl_hyperevm_defi"]
    r_evm = h.invoke_script_app(
        "run_hl_hyperevm_defi_scan",
        [
            "--output-dir", str(evm_out),
            "--rpc-urls", "https://slow.local/evm,https://fast.local/evm",
            "--max-spot-arb-rpc-latency-ms", "200.0",
        ],
        monkeypatch=monkeypatch,
        root_dir=tmp_path / "cli_evm",
    )
    assert r_evm.exit_code == 0, r_evm.output
    assert (evm_out / "snapshot.json").is_file()
    assert (evm_out / "report.md").is_file()
    snap = h.read_state_json(evm_out / "snapshot.json")
    assert snap["chain"]["chain_id"] == 999
    assert snap["chain"]["rpc_latency_ms"] < 200.0
    h.assert_no_secrets_in_text((evm_out / "report.md").read_text(encoding="utf-8"))

    # 2. A-S MM v3 + T-KAN calibration + offline L2 replay CLI
    rng = np.random.default_rng(21)
    x_mat = rng.normal(0.0, 1.0, size=(80, 12))
    y_vec = 0.8 * x_mat[:, 0] - 0.4 * x_mat[:, 1] + rng.normal(0.0, 0.15, size=80)
    fc = tkan.TemporalKANSplineForecaster(n_knots=5, lags=(0, 1, 4))
    fc.fit(x_mat, y_vec)
    h.write_state_json(e2e_sleeve_dirs["hl_mm_calibration"] / "tkan_models.json", {"PENDLE": fc.to_dict()})

    # Construct deterministic oscillating L2 book for PENDLE (spread ~8 bps) so passive quotes get filled
    l2_rows: list[dict[str, Any]] = []
    for i in range(25):
        mid = 5.0 + 0.006 * math.sin(i * 0.9)
        half = mid * (8.0 / 2.0) / 1e4
        l2_rows.append(
            {
                "coin": "PENDLE",
                "book_time_ms": e2e_base_now_ms + i * 5_000,
                "best_bid": round(mid - half, 6),
                "best_ask": round(mid + half, 6),
                "bid_sz1": 200.0,
                "ask_sz1": 200.0,
                "imbalance5": 0.1 * math.cos(i),
                "mid_px": round(mid, 6),
                "microprice": round(mid, 6),
                "book_spread_bps": 8.0,
            }
        )
    l2_path = tmp_path / "pendle_l2.parquet"
    pd.DataFrame(l2_rows).to_parquet(l2_path, index=False)

    mm_out = tmp_path / "mm_out"
    r_mm = h.invoke_script_app(
        "run_hl_mm_testnet",
        [
            "--replay-l2", str(l2_path),
            "--coins", "PENDLE",
            "--hip3-growth-mode",
            "--min-book-spread-bps", "5.0",
            "--output-dir", str(mm_out),
        ],
        monkeypatch=monkeypatch,
        root_dir=tmp_path / "cli_mm",
    )
    assert r_mm.exit_code == 0, r_mm.output
    mm_summary = h.read_state_json(mm_out / "summary.json")
    assert mm_summary["params"]["hip3_growth_mode"] is True
    assert mm.ASParams(**mm_summary["params"]).effective_maker_fee_bps() == pytest.approx(0.30)
    assert mm_summary["summaries"]["PENDLE"]["fills_count"] >= 1

    # 3. Multi-tick MM paper queue + T-KAN decay halt + passive leg + STP guardrails
    rt_params = mm.ASParams.retargeted_hip3_growth()
    q1 = mm.run_mm_paper_queue_tick(
        e2e_data_root,
        coins=("PENDLE",),
        snapshots={"PENDLE": h.make_l2_book(5.0, spread_bps=8.0)},
        params=rt_params,
        now_ms=e2e_base_now_ms,
        tkan_forecasters={"PENDLE": fc},
    )
    q2 = mm.run_mm_paper_queue_tick(
        e2e_data_root,
        coins=("PENDLE",),
        snapshots={"PENDLE": h.make_l2_book(5.002, spread_bps=8.0)},
        params=rt_params,
        now_ms=e2e_base_now_ms + 30_000,
        tkan_forecasters={"PENDLE": fc},
    )
    p_sum = q2["summaries"]["PENDLE"]
    assert q1["summaries"]["PENDLE"]["halt_reason"] is None
    assert "tkan_tilt_bps" in p_sum and "tkan_alpha_ic" in p_sum and "tkan_confidence_scale" in p_sum and "tkan_decayed" in p_sum

    mon = tkan.RollingAlphaDecayMonitor(window_size=25, min_samples=10, full_ic_threshold=0.08, zero_ic_threshold=0.0)
    for idx in range(20):
        pred = float(idx - 10)
        snap_dec = mon.update(pred, -pred)
    assert snap_dec.decayed is True
    dec_halt = mm.compute_as_quotes(
        h.make_as_l2_snapshot("PENDLE", mid_px=5.0, spread_bps=8.0),
        h.make_asset_spec("PENDLE", sz_decimals=0, growth_mode=True),
        inventory_sz=0.0,
        sigma_tau_bps=10.0,
        params=mm.ASParams(hip3_growth_mode=True, tkan_halt_on_decay=True),
        tkan_decayed=True,
    )
    assert dec_halt.halt_reason == "tkan_alpha_decayed"

    passive_q = mm.compute_passive_execution_quote(
        "ETH",
        "long",
        l2_book=h.make_l2_book(2500.0, spread_bps=4.0),
        notional_usd=2_000.0,
    )
    assert passive_q.tif == "Alo" and passive_q.post_only_safe is True and passive_q.limit_px < passive_q.best_ask

    reg = te.SubAccountRegistry(
        {
            "stat_arb": "0x1111111111111111111111111111111111111111",
            "mm_as": "0x2222222222222222222222222222222222222222",
        }
    )
    planned = [te.PlannedOrder(coin="ETH", side="buy", limit_px=2501.0, sz=0.5, notional_usd=1250.5)]
    surviving, conflicts = pn.check_subaccount_stp_conflicts(
        planned,
        {
            reg.address_for("mm_as"): [{"coin": "ETH", "side": "A", "limitPx": 2495.0}],
        },
        own_subaccount=reg.address_for("stat_arb"),
    )
    assert surviving == []
    assert len(conflicts) == 1
    h.assert_testnet_hard_pinned()
