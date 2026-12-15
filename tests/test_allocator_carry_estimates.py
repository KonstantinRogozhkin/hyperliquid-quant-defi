"""Regression tests for allocator estimates that over-rewarded quoted carry and starved proven sleeves.

Prod 2026-12-14: HIP-3 quoted 97.5% APR on a 1.7% realized track, a reserve-heavy sleeve showed Sharpe 4
while earning below Tier-0, an idle Micro-Alpha floor was never released, and a 0.85% two-day dip after a
config change erased xs_funding_shock's +14% history (expected APR 3.3%).
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from hl_quant import hl_autopilot as ap
from hl_quant.autopilot import expected_returns as er
from hl_quant.portfolio.projection import _sleeve_sharpe_and_vol
from scripts.analytics import run_hl_unified_portfolio_tick as up_cli
from tests.test_r3_domain_d_fixes import _make_sleeves


def _hourly(total_return: float, hours: int) -> tuple[list[float], list[float]]:
    return [total_return / hours] * hours, [1.0] * hours


def _carry_sleeve(quote_apr: float, realized_total: float, hours: int) -> dict:
    rets, dts = _hourly(realized_total, hours)
    return {"active": True, "apr_pct": quote_apr, "returns": rets, "returns_dt_hours": dts}


def test_quoted_carry_apr_is_shrunk_toward_realized_track() -> None:
    cfg = ap.AutopilotConfig()
    hours = 17 * 24
    realized_apr = 0.0008 * 8760.0 / hours * 100.0  # ~1.7%
    sleeves = {"hip3_paper": _carry_sleeve(97.5, 0.0008, hours)}
    est = er.estimate_sleeve_expected_apr_pct("hip3_paper", sleeves, cfg=cfg, tier0_apr_pct=7.23)
    w = hours / (hours + 72.0)
    assert est == pytest.approx(w * realized_apr + (1.0 - w) * 97.5, abs=1e-3)
    assert est < 20.0


def test_quoted_carry_keeps_quote_when_young_or_below_history_or_disabled() -> None:
    cfg = ap.AutopilotConfig()
    young = {"hip3_paper": _carry_sleeve(60.0, 0.0001, 12)}  # < 24h of track
    assert er.estimate_sleeve_expected_apr_pct("hip3_paper", young, cfg=cfg, tier0_apr_pct=7.0) == pytest.approx(60.0)
    rich_history = {"cex_dex_paper": _carry_sleeve(10.0, 0.02, 15 * 24)}  # history ~49% APR, book quotes 10%
    assert er.estimate_sleeve_expected_apr_pct("cex_dex_paper", rich_history, cfg=cfg, tier0_apr_pct=7.0) == pytest.approx(
        10.0
    )
    off = ap.AutopilotConfig(carry_quote_realized_half_life_days=0.0)
    sleeves = {"hip3_paper": _carry_sleeve(97.5, 0.0008, 17 * 24)}
    assert er.estimate_sleeve_expected_apr_pct("hip3_paper", sleeves, cfg=off, tier0_apr_pct=7.0) == pytest.approx(97.5)
    reserve = {"tier0_lending_reserve": {"active": True, "apr_pct": 7.23, "returns": [-0.01] * 48}}
    assert er.estimate_sleeve_expected_apr_pct("tier0_lending_reserve", reserve, cfg=cfg, tier0_apr_pct=7.23) == pytest.approx(
        7.23
    )


def test_sharpe_in_excess_of_tier0_turns_negative_for_reserve_heavy_sleeve() -> None:
    # 1.86% APR with tiny noise: a large raw Sharpe, but below a 7.23% reserve.
    rets = [0.0186 / 8760.0 * (1.0 + (0.5 if i % 2 else -0.5)) for i in range(400)]
    dts = [1.0] * len(rets)
    raw, _ = _sleeve_sharpe_and_vol(rets, dt_hours=dts)
    excess, _ = _sleeve_sharpe_and_vol(rets, dt_hours=dts, rf_apr=0.0723)
    assert raw > 1.0
    assert excess < 0.0


def _epoch_sleeve(pre: list[float], epoch: list[float]) -> dict:
    return {
        "returns": epoch,
        "returns_dt_hours": [4.0] * len(epoch),
        "full_returns": pre + epoch,
        "full_returns_dt_hours": [4.0] * (len(pre) + len(epoch)),
        "starting_capital_usd": 50_000.0,
        "equity_usd": 57_000.0,
    }


def test_volatile_basket_keeps_profitable_history_through_small_post_upgrade_dip() -> None:
    pre = [0.02, -0.015, 0.025, -0.01, 0.03, -0.02, 0.015, 0.01] * 6  # +14% over 8 days, ~1.9% per 4h tick
    epoch = [-0.0085 / 12] * 12  # -0.85% over 48h after a config change
    rets, _ = er._select_payback_return_series(_epoch_sleeve(pre, epoch))
    assert len(rets) == len(pre) + len(epoch)


def test_smooth_sleeve_still_drops_history_after_post_upgrade_loss() -> None:
    pre = [0.0004, 0.0005] * 24
    epoch = [-0.0085 / 12] * 12
    rets, _ = er._select_payback_return_series(_epoch_sleeve(pre, epoch))
    assert rets == epoch
    assert er._epoch_loss_tolerance(pre + epoch, None, n_epoch=len(epoch), epoch_hours=48.0) == pytest.approx(0.005)


def test_epoch_loss_tolerance_scales_with_pre_epoch_sigma() -> None:
    pre = [0.01, -0.01] * 10
    tol = er._epoch_loss_tolerance(pre + [0.0] * 4, [4.0] * 24, n_epoch=4, epoch_hours=16.0)
    sigma_h = float(__import__("numpy").std([r / 2.0 for r in pre], ddof=1))
    assert tol == pytest.approx(2.0 * sigma_h * math.sqrt(16.0))


def _ma_weight(*, last_trade_ms: int | None, now_ms: int, positions: int = 0, filled: int | None = None) -> float:
    sleeves = _make_sleeves(ma_last_tick_ms=now_ms - 10 * 60_000)  # cron ticked 10 min ago
    sleeves["micro_alpha_paper"]["positions_count"] = positions
    if filled is not None:
        sleeves["micro_alpha_paper"]["filled_positions_count"] = filled
    if last_trade_ms is not None:
        sleeves["micro_alpha_paper"]["last_trade_ms"] = last_trade_ms
    cfg = ap.AutopilotConfig(min_micro_alpha_weight=0.04, enable_dynamic_idle_floor_release=True, enable_go_live_gate_scaling=False)
    w = ap.compute_autopilot_target_weights(
        sleeves, cta_active=False, cfg=cfg, now_ms=now_ms, enable_dynamic_idle_floor_release=True
    )
    return float(w["micro_alpha_paper"])


def test_idle_micro_alpha_floor_is_released_despite_fresh_ticks() -> None:
    now = 1_797_254_835_016
    ten_days = 10 * 24 * 3_600_000
    assert _ma_weight(last_trade_ms=now - ten_days, now_ms=now) < 0.04 - 1e-4
    assert _ma_weight(last_trade_ms=0, now_ms=now) < 0.04 - 1e-4
    assert _ma_weight(last_trade_ms=now - 3 * 3_600_000, now_ms=now) >= 0.04 - 1e-4  # traded today
    assert _ma_weight(last_trade_ms=now - ten_days, now_ms=now, positions=1) >= 0.04 - 1e-4
    # A resting, unfilled H2 ALO order is not activity.
    assert _ma_weight(last_trade_ms=0, now_ms=now, positions=1, filled=0) < 0.04 - 1e-4


@pytest.mark.parametrize(
    ("doc_extra", "exempt"),
    [
        ({"last_trade_ms": 0}, False),
        ({"last_trade_ms": -1}, False),
        ({"last_trade_ms": "recent"}, True),
        ({"last_trade_ms": 0, "settlement_positions": {"BTC": {"notional_usd": 6000.0}}}, True),
        ({"last_trade_ms": 0, "positions": {"BTC": {"status": "resting_alo"}}}, False),
        ({"last_trade_ms": 0, "positions": {"BTC": {"status": "open"}}}, True),
    ],
)
def test_unified_runner_exempts_micro_alpha_only_when_recently_active(tmp_path: Path, doc_extra: dict, exempt: bool) -> None:
    now = 1_797_254_835_016
    if doc_extra.get("last_trade_ms") == "recent":
        doc_extra = {"last_trade_ms": now - 3 * 3_600_000}
    ma_dir = tmp_path / "hl_micro_alpha_paper"
    ma_dir.mkdir(parents=True)
    doc = {"equity_usd": 25_000.0, "starting_capital_usd": 25_000.0, "last_tick_ms": now - 60_000, "positions": {}}
    (ma_dir / "state.json").write_text(json.dumps({**doc, **doc_extra}), encoding="utf-8")
    assert ("hl_micro_alpha_paper" in up_cli._resolve_idle_floor_exempt_sleeves(tmp_path, now_ms=now)) is exempt


def test_quote_shrinkage_uses_whole_track_across_config_epochs() -> None:
    cfg = ap.AutopilotConfig()
    hours = 17 * 24
    full_rets, full_dts = _hourly(0.0008, hours)
    sleeve = {
        "active": True,
        "apr_pct": 97.5,
        "returns": full_rets[-6:],  # a fresh config epoch alone would leave the quote untouched
        "returns_dt_hours": full_dts[-6:],
        "full_returns": full_rets,
        "full_returns_dt_hours": full_dts,
    }
    est = er.estimate_sleeve_expected_apr_pct("hip3_paper", {"hip3_paper": sleeve}, cfg=cfg, tier0_apr_pct=7.23)
    assert est < 20.0


def _raw_mn_scores(monkeypatch, *, hip3_apr: float, hip3_prior: float) -> dict[str, float]:
    from hl_quant.autopilot import weight_priors as wp

    monkeypatch.setitem(wp.DEFAULT_BASE_WEIGHTS, "hip3_paper", hip3_prior)
    rets = [0.0002, -0.0001, 0.00015, 0.0001] * 12
    dts = [4.0] * len(rets)
    sleeves = {
        name: {"active": True, "positions_count": 2, "apr_pct": apr, "returns": rets, "returns_dt_hours": dts}
        for name, apr in (("hip3_paper", hip3_apr), ("cex_dex_paper", 20.0))
    }
    sleeves["tier0_lending_reserve"] = {"active": True, "apr_pct": 7.25}
    names = ["hip3_paper", "cex_dex_paper"]
    sharpe, vol = _sleeve_sharpe_and_vol(rets, dt_hours=dts)
    return wp._compute_raw_mn_optimizer_scores(
        names,
        sleeves,
        daily_returns=None,
        cfg=ap.AutopilotConfig(carry_tilt_strength=2.5, carry_quote_realized_half_life_days=0.0),
        rets_map={n: rets for n in names},
        dts_map={n: dts for n in names},
        sharpe_map={n: sharpe for n in names},
        vol_map={n: vol for n in names},
        shrunk_quality_scores={},
        sa_confirmed=False,
        ma_confirmed=False,
    )


def test_fixed_prior_is_dropped_for_sleeves_expected_below_tier0(monkeypatch) -> None:
    # 1% expected vs 7.25% Tier-0 (excess -6.25% at strength 2.5): the prior no longer counts at all.
    low = [_raw_mn_scores(monkeypatch, hip3_apr=1.0, hip3_prior=p)["hip3_paper"] for p in (0.2, 0.5)]
    assert low[0] == pytest.approx(low[1])
    # At or above Tier-0 the prior keeps its full say.
    fair = [_raw_mn_scores(monkeypatch, hip3_apr=9.0, hip3_prior=p)["hip3_paper"] for p in (0.2, 0.5)]
    assert fair[1] - fair[0] == pytest.approx(0.5 * 0.3)
    # In between it is scaled linearly: excess -2% -> 1 + 2.5 * (-0.2) = 0.5 of the prior.
    mid = [_raw_mn_scores(monkeypatch, hip3_apr=5.25, hip3_prior=p)["hip3_paper"] for p in (0.2, 0.5)]
    assert mid[1] - mid[0] == pytest.approx(0.5 * 0.3 * 0.5)


def test_expected_apr_breakdown_explains_quote_churn_and_realized_blend() -> None:
    cfg = ap.AutopilotConfig()
    hours = 17 * 24
    sleeve = _carry_sleeve(9.0, 0.0001, hours)  # quote 9%, realized ~0.13% APR
    sleeve["churn_fee_drag_apr_pct"] = 4.0
    sleeves = {"cex_dex_paper": sleeve, "tier0_lending_reserve": {"active": True, "apr_pct": 7.25}}
    info = er.explain_sleeve_expected_apr_pct("cex_dex_paper", sleeves, cfg=cfg, tier0_apr_pct=7.25)
    expected = er.estimate_sleeve_expected_apr_pct("cex_dex_paper", sleeves, cfg=cfg, tier0_apr_pct=7.25)
    assert info["source"] == "quote"
    assert info["expected_apr_pct"] == pytest.approx(expected, abs=1e-3)
    assert info["quote_net_apr_pct"] == pytest.approx(5.0)
    assert info["realized_hours"] == pytest.approx(hours)
    assert info["blended_apr_pct"] == pytest.approx(expected, abs=1e-3)
    assert info["capped_by_quote"] is False
    assert er.explain_sleeve_expected_apr_pct("tier0_lending_reserve", sleeves, cfg=cfg, tier0_apr_pct=7.25)["source"] == "quote"
    assert er.explain_sleeve_expected_apr_pct("crisis_cta", {"crisis_cta": {"apr_pct": 5.0}}, cfg=cfg, tier0_apr_pct=7.25) == {
        "source": "model",
        "expected_apr_pct": 5.0,
    }


def test_expected_apr_breakdown_reports_robust_xs_branch() -> None:
    cfg = ap.AutopilotConfig(enable_robust_xs_expected_apr=True)
    rets = [0.01, -0.004, 0.006, 0.002, -0.003, 0.004] * 8
    sleeves = {"xs_funding_vr_paper": {"active": True, "returns": rets, "returns_dt_hours": [4.0] * len(rets), "reserve_apr_pct": 7.2}}
    info = er.explain_sleeve_expected_apr_pct("xs_funding_vr_paper", sleeves, cfg=cfg, tier0_apr_pct=7.25)
    assert info["source"] == "robust_xs"
    assert info["reserve_apr_pct"] == pytest.approx(7.2)
    assert {"days", "trimmed_mean_apr_pct", "se_apr_pct", "w_obs"} <= set(info)


def test_rebalance_carry_diag_lists_breakdown_for_held_and_targeted_sleeves() -> None:
    cfg = ap.AutopilotConfig()
    sleeves = {
        "hip3_paper": _carry_sleeve(97.5, 0.0008, 17 * 24),
        "tier0_lending_reserve": {"active": True, "apr_pct": 7.25},
    }
    _, diag = er.compute_rebalance_expected_daily_carry_usd(
        {"hip3_paper": 0.07, "tier0_lending_reserve": 0.93, "cross_dex_paper": 0.0},
        {"hip3_paper": 0.03, "tier0_lending_reserve": 0.97, "cross_dex_paper": 0.0},
        sleeves,
        gross_equity_usd=250_000.0,
        cfg=cfg,
        tier0_apr_pct=7.25,
    )
    assert set(diag["expected_apr_breakdown"]) == {"hip3_paper", "tier0_lending_reserve"}
    assert diag["expected_apr_breakdown"]["hip3_paper"]["quote_apr_pct"] == pytest.approx(97.5)


def test_hip3_quote_clips_a_single_dislocated_pair() -> None:
    from hl_quant.autopilot import sleeve_metrics as sm

    positions = {
        "EWY": {"short_notional_usd": 2615.0, "ewma_spread_apr_pct": 2488.0},
        "IREN": {"short_notional_usd": 1246.0, "ewma_spread_apr_pct": 45.6},
    }
    kw = dict(
        equity_usd=50_000.0,
        swept_usd=38_000.0,
        reserve_apr_pct=7.28,
        notional_keys=("short_notional_usd",),
        apr_keys=("ewma_spread_apr_pct",),
    )
    assert sm._weighted_positions_carry_apr_pct(positions, **kw) == pytest.approx(100.0)  # pinned at the cap
    clipped = sm._weighted_positions_carry_apr_pct(positions, max_position_apr_pct=200.0, **kw)
    expected = (2615.0 * 2.0 + 1246.0 * 0.456 + 38_000.0 * 0.0728) / 50_000.0 * 100.0
    assert clipped == pytest.approx(round(expected, 2))
