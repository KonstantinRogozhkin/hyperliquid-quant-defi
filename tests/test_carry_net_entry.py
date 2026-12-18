"""Scheduled carry policy and protected idle-cash accounting."""

from dataclasses import asdict

import pytest

from hl_quant import hl_boros_paper as bp
from hl_quant import hl_hip3_paper as hp
from hl_quant import hl_listing_short_paper as listing
from hl_quant.apps.hip3 import valuation as hip3_valuation
from hl_quant.alpha.carry.entry_economics import CarryAdmission, net_locked_roe
from hl_quant.common.io import read_json_safe, write_json_atomic
from hl_quant.diagnostics.doctor import evaluate_system_invariants
from hl_quant.hl_strategy_updates import build_strategy_detail_payload
from tests.test_hl_boros_paper import _make_market
from tests.test_hl_hip3_paper import _mkt, _tight_book
from tests.test_reserve_guard import HOUR, T, healthy


def test_hip3_cost_on_both_margins_and_short_horizon():
    assert net_locked_roe(spread_apr_pct=100, cost_bps=10, horizon_hours=12, margin_fraction=0.5) == pytest.approx(54)
    assert net_locked_roe(spread_apr_pct=100, cost_bps=10, horizon_hours=6, margin_fraction=0.5) < 0


@pytest.mark.parametrize("history", [(), ("short",), ("long",), ("short", "long")])
def test_hip3_loss_blocks_reentry_after_restart_but_not_emergency_exit(tmp_path, monkeypatch, history):
    cfg = hp.Hip3PaperConfig(
        min_clean_streak=1,
        min_hold_hours_before_soft_exit=24,
        entry_apr_pct=20,
        use_taker_fees=True,
        use_passive_alo=False,
        block_off_hours_entries=False,
        max_payback_hours=24,
        min_roe_excess_over_reserve_apr_pct=4,
        reserve_benchmark_apr_pct=10,
    )

    def tick(h, flipped=False):
        return hp.run_hip3_paper_tick(
            state_dir=tmp_path / "hl_hip3_paper",
            cfg=cfg,
            now_ms=T + h * HOUR,
            net_entry_guard=True,
            markets=None if flipped else [_mkt("io", "NVDA", 150, 505), _mkt("xyz", "NVDA", 150, 5)],
            book_fetcher=lambda _: _tight_book(150),
        )

    first = tick(0)["state"]
    assert first["carry_forward"]["opened"] == 1
    assert first["config_hash"] == first["carry_forward"]["config_hash"]
    pos = first["positions"]["NVDA"]
    markets = [_mkt("io", "NVDA", 150, -495), _mkt("xyz", "NVDA", 150, 5)]
    monkeypatch.setattr(hp.hip3, "fetch_hip3_builders_and_markets", lambda *args, **kwargs: ([], markets))
    rates = {"short": -0.0002, "long": 0.0001}
    observations = {(T, pos[f"{side}_symbol"]): rates[side] for side in history}
    # The MTM phase resolves the name in its own module (the hl_hip3_paper facade only re-exports it).
    monkeypatch.setattr(hip3_valuation, "settled_funding_by_position", lambda *args, **kwargs: observations)
    close = tick(1, True)
    assert close["trades"][0]["exit_reason"] == "apr_decay"
    assert close["state"]["carry_reentry_until_ms"]["NVDA"] == T + 25 * HOUR
    waiting = tick(2)["state"]
    assert not waiting["positions"]
    report = waiting["carry_forward"]
    assert report["closed"] == report["losses"] == report["cooldown_rejections"] == 1
    expected = sum((1 if side == "short" else -1) * pos[f"{side}_qty"] * 150 * rates[side] for side in history)
    assert report["history_funding_usd"] == pytest.approx(expected, abs=0.0001)
    assert report["modeled_funding_usd"] == pytest.approx(report["funding_usd"] - expected, abs=0.0001)
    assert report["net_pnl_usd"] == close["trades"][0]["final_net_pnl_usd"]
    assert report["cost_usd"] == close["trades"][0]["round_trip_cost_usd"]
    detail = build_strategy_detail_payload(tmp_path, "hip3_paper", analytics={})
    assert detail["carry_forward"] == report
    assert "NVDA" not in tick(25)["state"]["carry_reentry_until_ms"]


def test_boros_locked_roe_includes_fees_once_and_preserves_profitable_market():
    cfg = bp.BorosPaperConfig(enable_settle_fee_accrual=True, collateral_margin_ratio=0.5, max_breakeven_ttm_ratio=0.4)
    market = asdict(_make_market(market_id=1, symbol="HL-BTC", underlying="BTC", best_bid=19, best_ask=20, floating=10))
    market["settle_fee_apr_pct"] = 1.5
    assert bp._evaluate_candidate_full(market, cfg)[0] is not None
    candidate, reason, _, mask = bp._evaluate_candidate_full(market, cfg, net_entry_guard=True)
    assert candidate is None
    assert reason == "locked_roe_below_tier0_hurdle" and reason in mask
    market["floating_apr_pct"] = 4
    result = bp._evaluate_candidate_full(market, cfg, net_entry_guard=True)[0]
    assert result and result["min_payback_hours_at_entry"] == pytest.approx(19 / (15 - 1.5) * 87.6, abs=0.01)


def test_carry_legacy_closes_block_but_do_not_contaminate_forward():
    state = {}
    gate = CarryAdmission(state, {"cost": 5}, T)
    loss = {"round_trip_cost_usd": 1, "final_net_pnl_usd": -1, "funding_pnl_usd": 0}
    gate.close("42", {}, loss, cooldown_hours=48)
    assert gate.report["closed"] == 0
    pos = gate.open()
    gate.close("43", pos, {**loss, "funding_pnl_usd": 2}, cooldown_hours=48)
    assert set(gate.until) == {"42"}
    assert gate.report["modeled_funding_usd"] == 2
    assert not CarryAdmission(state, {"cost": 6}, T + 48 * HOUR).report["closed"]


def test_listing_sweep_needs_fresh_data_and_never_backfills(tmp_path, monkeypatch):
    monkeypatch.setattr(listing, "_fetch_universe_and_marks", lambda *_: ([{"name": "BTC"}], {"BTC": 50_000.0}))
    folder = tmp_path / "hl_listing_short_paper"

    def tick(h, *, enabled=True, quotes=True, rate=True):
        now = T + h * HOUR
        if quotes:
            healthy(tmp_path, now)
            if rate:
                write_json_atomic(
                    tmp_path / "hl_hyperevm_defi/snapshot.json", {"observed_at_ms": now, "tier0_lending_apr_pct": 8.76}
                )
        cfg = listing.default_listing_short_config(starting_capital_usd=50_000, enable_idle_cash_sweep=enabled)
        listing.run_listing_short_paper_tick(None, state_dir=folder, cfg=cfg, now_ms=now, force=True)
        return read_json_safe(folder / "state.json")

    tick(0, enabled=False)
    assert tick(1, rate=False)["reserve_guard_reason"] == "rate_unavailable"
    assert tick(2)["swept_treasury_usd"] == 50_000
    assert tick(3)["cum_idle_yield_usd"] == pytest.approx(0.5)
    blocked = tick(4, quotes=False)
    assert blocked["swept_treasury_usd"] == 0
    assert blocked["free_cash_usd"] == 50_000.5
    assert tick(5)["cum_idle_yield_usd"] == pytest.approx(0.5)
    assert tick(6, enabled=False)["swept_treasury_usd"] == 0
    assert tick(7)["cum_idle_yield_usd"] == pytest.approx(0.5)


def test_doctor_excludes_only_protected_cash(tmp_path):
    overview = {
        "hip3_paper": {
            "equity_usd": 1000,
            "margin_locked_usd": 500,
            "free_cash_usd": 215,
            "margin_buffer_usd": 50,
            "swept_treasury_usd": 285,
        }
    }
    checks, _, _ = evaluate_system_invariants(tmp_path, overview=overview, now_ms=T)
    invariant = next(i for i in checks if i["id"] == "INV-11")
    assert invariant["status"] == "PASS"
    assert invariant["evidence"]["protected_margin_buffer_usd"] == 50
    assert invariant["evidence"]["gross_unswept_cash_usd"] == 215
    assert invariant["evidence"]["total_unswept_cash_usd"] == 165
