from __future__ import annotations

import json
from pathlib import Path

import pytest

from hl_quant import hl_hip3_builder_arb as hip3
from hl_quant import hl_hip3_paper as hp


def _mkt(
    dex: str,
    base: str,
    mark: float,
    apr: float,
    *,
    oracle: float | None = None,
    vol: float = 10_000_000.0,
    only_isolated: bool = False,
    growth_mode: bool = True,
) -> hip3.Hip3BuilderMarket:
    ora = oracle if oracle is not None else mark
    return hip3.Hip3BuilderMarket(
        dex=dex,
        dex_full_name=dex,
        full_symbol=f"{dex}:{base}",
        base_symbol=base,
        mark_px=mark,
        oracle_px=ora,
        basis_vs_oracle_bps=round((mark - ora) / ora * 1e4, 2) if ora > 0 else 0.0,
        funding_rate_h=apr / (hip3.HOURS_PER_YEAR * 100.0),
        funding_apr_pct=apr,
        day_vol_usd=vol,
        oi_usd=5_000_000.0,
        only_isolated=only_isolated,
        max_leverage=10,
        growth_mode=growth_mode,
        deployer_fee_scale=1.0,
        est_taker_fee_bps=0.9 if growth_mode else 4.5,
        est_maker_fee_bps=0.3 if growth_mode else 1.5,
    )


def _tight_book(px: float):
    half = px * 0.0001  # 1 bp half-spread, deep size
    return ([(px - half, 500.0)], [(px + half, 500.0)])


def test_hip3_paper_lifecycle_streak_split_margin_funding_and_decay_exit(tmp_path: Path):
    def fake_book(sym: str):
        if "NVDA" in sym:
            return _tight_book(150.0)
        return _tight_book(100.0)

    t0 = 1_795_800_000_000
    cfg = hp.Hip3PaperConfig(
        starting_capital_usd=50_000.0,
        slot_notional_usd=5_000.0,
        per_leg_leverage=2.0,
        min_clean_streak=2,
        entry_apr_pct=20.0,
        exit_apr_pct=6.0,
        use_taker_fees=True,
        use_passive_alo=False,
        require_cost_or_ewma_for_soft_exit=False,
        # Payback now charges the L2 slip on exit too (2x), which puts this 35%-APR fixture at ~26h.
        max_payback_hours=48.0,
    )
    mkts_open = [
        _mkt("io", "NVDA", 150.0, 40.0, only_isolated=False, growth_mode=True),
        _mkt("xyz", "NVDA", 150.0, 5.0, only_isolated=False, growth_mode=True),  # +35% spread
    ]

    # Tick 1: streak=1 < 2 -> blocked by clean_streak gate
    r1 = hp.run_hip3_paper_tick(state_dir=tmp_path, cfg=cfg, now_ms=t0, markets=mkts_open, book_fetcher=fake_book)
    assert r1["state"]["positions"] == {}
    assert r1["gated_stats"]["skipped_streak"] == 1

    # Tick 2 (+4h): streak=2 >= 2 -> opens Cross NVDA ($5,000/leg -> $5,000 split margin at 2x)
    r2 = hp.run_hip3_paper_tick(
        state_dir=tmp_path, cfg=cfg, now_ms=t0 + 4 * 3_600_000, markets=mkts_open, book_fetcher=fake_book
    )
    assert list(r2["state"]["positions"].keys()) == ["NVDA"]
    pos = r2["state"]["positions"]["NVDA"]
    assert pos["short_symbol"] == "io:NVDA"
    assert pos["long_symbol"] == "xyz:NVDA"
    assert pos["leg_notional_usd"] == pytest.approx(5_000.0)
    assert pos["margin_locked_usd"] == pytest.approx(5_000.0)
    assert pos["margin_mode"] == "cross"
    assert pos["both_growth_mode"] is True
    assert pos["entry_fee_bps"] == pytest.approx(1.8)  # 0.9 + 0.9 bps Growth Mode taker
    assert r2["state"]["margin_locked_usd"] == pytest.approx(5_000.0)

    # Tick 3 (+10h hold): accrues 10h of +35% APR funding (~$1.997) with zero basis drift
    r3 = hp.run_hip3_paper_tick(
        state_dir=tmp_path, cfg=cfg, now_ms=t0 + 14 * 3_600_000, markets=mkts_open, book_fetcher=fake_book
    )
    pos3 = r3["state"]["positions"]["NVDA"]
    expected_10h_fund = 5_000.0 * (35.0 / 100.0) * (10.0 / 8760.0)
    assert pos3["hours_held"] == pytest.approx(10.0)
    assert pos3["cum_funding_usd"] == pytest.approx(expected_10h_fund, abs=0.05)
    assert pos3["cum_basis_mtm_usd"] == pytest.approx(0.0, abs=0.01)

    # Tick 4 (+4h): spread collapses to 3% (< 6% exit_apr_pct) -> closes cleanly!
    mkts_decay = [
        _mkt("io", "NVDA", 150.0, 8.0, only_isolated=False, growth_mode=True),
        _mkt("xyz", "NVDA", 150.0, 5.0, only_isolated=False, growth_mode=True),
    ]
    r4 = hp.run_hip3_paper_tick(
        state_dir=tmp_path, cfg=cfg, now_ms=t0 + 18 * 3_600_000, markets=mkts_decay, book_fetcher=fake_book
    )
    assert r4["state"]["positions"] == {}
    assert r4["state"]["margin_locked_usd"] == pytest.approx(0.0)
    assert r4["state"]["closed_pairs_count"] == 1
    assert r4["trades"][0]["action"] == "CLOSE"
    assert r4["trades"][0]["exit_reason"] == "apr_decay"

    md = hp.format_hip3_paper_markdown(r3)
    rich = hp.format_hip3_paper_telegram_rich_html(r3)
    assert "HIP-3 Cross-Builder Split-Margin Paper Tracker" in md
    assert "NVDA" in md
    assert "<table bordered striped>" in rich


def test_hip3_paper_oracle_guard_isolated_half_sizing_and_external_streak(tmp_path: Path):
    def fake_book(sym: str):
        return _tight_book(100.0)

    t0 = 1_795_900_000_000
    # Seed external frontier persistence summary with clean_streak=3 for MU and clean_streak=2 for SKHX
    frontier_summary = tmp_path / "latest_summary.json"
    frontier_summary.write_text(
        json.dumps(
            {
                "hip3_persistence": [
                    {
                        "base_symbol": "MU",
                        "short_symbol": "io:MU",
                        "long_symbol": "xyz:MU",
                        "active_in_latest_tick": True,
                        "clean_streak": 3,
                        "direction_flips": 0,
                    },
                    {
                        "base_symbol": "SKHX",
                        "short_symbol": "io:SKHX",
                        "long_symbol": "xyz:SKHX",
                        "active_in_latest_tick": True,
                        "clean_streak": 2,
                        "direction_flips": 0,
                    },
                ]
            }
        ),
        encoding="utf-8",
    )

    # MU is clean (oracle div 3 bps) & onlyIsolated; SKHX has 30 bps oracle divergence -> MUST be rejected!
    mkts = [
        _mkt("io", "MU", 100.0, 90.0, oracle=100.03, only_isolated=True, growth_mode=True),
        _mkt("xyz", "MU", 100.0, 10.0, oracle=100.00, only_isolated=False, growth_mode=True),
        _mkt("io", "SKHX", 100.0, 180.0, oracle=100.30, only_isolated=False, growth_mode=True),
        _mkt("xyz", "SKHX", 100.0, 10.0, oracle=100.00, only_isolated=False, growth_mode=True),
    ]

    # 1. With allow_only_isolated=True, MU opens immediately on tick 1 via external streak at HALF notional ($2,500)
    r1 = hp.run_hip3_paper_tick(
        state_dir=tmp_path / "run_iso",
        cfg=hp.Hip3PaperConfig(allow_only_isolated=True, slot_notional_usd=5_000.0, isolated_slot_scale=0.5, block_off_hours_entries=False),
        now_ms=t0,
        markets=mkts,
        book_fetcher=fake_book,
        frontier_summary_path=frontier_summary,
    )
    assert list(r1["state"]["positions"].keys()) == ["MU"]
    assert r1["state"]["positions"]["MU"]["leg_notional_usd"] == pytest.approx(2_500.0)
    assert r1["state"]["positions"]["MU"]["margin_locked_usd"] == pytest.approx(2_500.0)
    assert r1["state"]["positions"]["MU"]["margin_mode"] == "isolated"
    assert r1["gated_stats"]["skipped_oracle"] == 1  # SKHX rejected!

    # 2. If MU's builder oracles suddenly diverge by 45 bps (> 35 bps exit threshold) -> emergency exit!
    mkts_oracle_shock = [
        _mkt("io", "MU", 100.0, 90.0, oracle=100.45, only_isolated=True, growth_mode=True),
        _mkt("xyz", "MU", 100.0, 10.0, oracle=100.00, only_isolated=False, growth_mode=True),
    ]
    r2 = hp.run_hip3_paper_tick(
        state_dir=tmp_path / "run_iso",
        cfg=hp.Hip3PaperConfig(allow_only_isolated=True, exit_oracle_div_bps=35.0),
        now_ms=t0 + 4 * 3_600_000,
        markets=mkts_oracle_shock,
        book_fetcher=fake_book,
    )
    assert r2["state"]["positions"] == {}
    assert r2["trades"][0]["action"] == "CLOSE"
    assert r2["trades"][0]["exit_reason"] == "oracle_divergence"

    # 3. With allow_only_isolated=False, MU is skipped cleanly
    r_no_iso = hp.run_hip3_paper_tick(
        state_dir=tmp_path / "run_cross_only",
        cfg=hp.Hip3PaperConfig(allow_only_isolated=False, block_off_hours_entries=False),
        now_ms=t0,
        markets=mkts,
        book_fetcher=fake_book,
        frontier_summary_path=frontier_summary,
    )
    assert r_no_iso["state"]["positions"] == {}
    assert r_no_iso["gated_stats"]["skipped_isolated"] == 1
    assert r_no_iso["gated_stats"]["skipped_oracle"] == 1


def test_hip3_growth_mode_oi_floor_basis_ranking_and_pre_payback_lock(tmp_path: Path):
    from dataclasses import replace

    def fake_book(sym: str):
        if sym == "io:BASIS":
            return ([(100.19, 200.0)], [(100.21, 200.0)])
        return ([(99.98, 200.0)], [(100.02, 200.0)])

    t0 = 1_795_700_000_000
    mkts = [
        # STD: not growth mode -> skipped when require_growth_mode=True
        _mkt("io", "STD", 100.0, 90.0, growth_mode=False),
        _mkt("xyz", "STD", 100.0, 10.0, growth_mode=True),
        # LOWOI: growth mode but oi_usd=500k < 2M -> skipped when min_leg_oi_usd=2M
        replace(_mkt("io", "LOWOI", 100.0, 90.0, growth_mode=True), oi_usd=500_000.0),
        _mkt("xyz", "LOWOI", 100.0, 10.0, growth_mode=True),
        # FLAT: 40% spread, 0 bps basis
        _mkt("io", "FLAT", 100.0, 50.0, growth_mode=True),
        _mkt("xyz", "FLAT", 100.0, 10.0, growth_mode=True),
        # BASIS: 38% spread, +20 bps favorable mark basis -> 38 + 0.25*20 = 43 > 40 -> wins max_slots=1!
        _mkt("io", "BASIS", 100.20, 48.0, oracle=100.0, growth_mode=True),
        _mkt("xyz", "BASIS", 100.00, 10.0, oracle=100.0, growth_mode=True),
    ]
    cfg = hp.Hip3PaperConfig(
        max_slots=1,
        min_clean_streak=2,
        min_streak_spacing_hours=0.40,
        min_tick_interval_ms=1_200_000,
        require_growth_mode=True,
        min_leg_oi_usd=2_000_000.0,
        basis_mean_reversion_weight=0.25,
        use_taker_fees=False,
        block_off_hours_entries=False,
        payback_bleed_exit_cost_ratio=0.35,
        min_hold_hours_before_soft_exit=4.0,
        exit_apr_pct=5.0,
        hard_flip_apr_pct=-8.0,
        exit_confirm_ticks=1,
        min_negative_exit_ticks=1,
    )
    d = tmp_path / "hip3"
    r1 = hp.run_hip3_paper_tick(state_dir=d, cfg=cfg, now_ms=t0, markets=mkts, book_fetcher=fake_book)
    assert r1["gated_stats"]["skipped_growth_mode"] == 1
    assert r1["gated_stats"]["skipped_oi"] == 1

    # exit_only at +15m does not starve full tick at +30m
    r_risk = hp.run_hip3_paper_tick(state_dir=d, cfg=cfg, now_ms=t0 + 900_000, markets=mkts, book_fetcher=fake_book, exit_only=True)
    assert r_risk["state"]["last_tick_ms"] == t0
    assert r_risk["state"]["last_risk_check_ms"] == t0 + 900_000

    r2 = hp.run_hip3_paper_tick(state_dir=d, cfg=cfg, now_ms=t0 + 1_800_000, markets=mkts, book_fetcher=fake_book)
    assert list(r2["state"]["positions"].keys()) == ["BASIS"]
    assert r2["state"]["positions"]["BASIS"]["payback_achieved"] is False

    # Soft decay at +5h (> 4h min_hold) is blocked while not payback_achieved
    mkts_decay = [
        _mkt("io", "BASIS", 100.20, 12.0, oracle=100.0, growth_mode=True),
        _mkt("xyz", "BASIS", 100.00, 10.0, oracle=100.0, growth_mode=True),
    ]
    r3 = hp.run_hip3_paper_tick(state_dir=d, cfg=cfg, now_ms=t0 + 5 * 3_600_000, markets=mkts_decay, book_fetcher=fake_book)
    assert "BASIS" in r3["state"]["positions"]


@pytest.mark.parametrize("reverse", [False, True])
def test_hip3_loss_on_apr_flip_requires_fresh_spaced_reentry(tmp_path: Path, reverse: bool):
    cfg = hp.Hip3PaperConfig(
        min_clean_streak=3, min_streak_spacing_hours=1.0, enable_soft_persistence_entry=True,
        entry_apr_pct=20, use_taker_fees=True, use_passive_alo=False,
        block_off_hours_entries=False, max_payback_hours=72,
        # The reversed direction keeps the negative ticks before the flip in its EWMA and history: those gates
        # would block it longer than the streak, which is what this test is about.
        use_ewma_entry_gate=False, min_half_life_to_breakeven_ratio=0.0,
    )

    def tick(hour: float, flipped: bool = False, *, exit_only: bool = False):
        return hp.run_hip3_paper_tick(
            state_dir=tmp_path, cfg=cfg, now_ms=1_795_800_000_000 + int(hour * 3_600_000), exit_only=exit_only,
            markets=[_mkt("io", "NVDA", 150, -95 if flipped else 105), _mkt("xyz", "NVDA", 150, 5)],
            book_fetcher=lambda _: _tight_book(150),
        )

    first = tick(0)
    pos = first["state"]["positions"]["NVDA"]
    assert pos["entry_mode"] == "soft_persistence_starter"
    # An emergency exit must still happen before min_hold_hours_before_soft_exit.
    exit_tick = tick(1, True, exit_only=reverse)
    close = exit_tick["trades"][0]
    assert close["exit_reason"] == "apr_decay"
    assert close["final_net_pnl_usd"] < 0
    assert close["paid_back"] is False
    assert close["min_payback_hours_at_entry"] == first["trades"][0]["min_payback_hours_at_entry"]
    assert exit_tick["state"]["reentry_requires_confirmation"] == ["NVDA"]
    assert exit_tick["state"]["clean_streaks"] == {}

    for hour in (2, 2.1, 3):
        waiting = tick(hour, reverse)
        assert waiting["state"]["positions"] == {}
        if hour == 2.1:
            assert waiting["status"] == "duplicate_hour_skipped"
        else:
            assert waiting["gated_stats"]["skipped_streak"] == 1
    resumed = tick(4, reverse)["state"]
    assert resumed["positions"]["NVDA"]["clean_streak"] == 3
    assert "reentry_requires_confirmation" not in resumed


def _open_nvda_pair(tmp_path: Path, t0: int) -> hp.Hip3PaperConfig:
    cfg = hp.Hip3PaperConfig(
        starting_capital_usd=50_000.0,
        slot_notional_usd=5_000.0,
        min_clean_streak=2,
        entry_apr_pct=20.0,
        use_taker_fees=True,
        use_passive_alo=False,
        max_payback_hours=48.0,
        block_off_hours_entries=False,
    )
    mkts = [_mkt("io", "NVDA", 150.0, 40.0), _mkt("xyz", "NVDA", 150.0, 5.0)]
    for k in range(2):
        hp.run_hip3_paper_tick(
            state_dir=tmp_path, cfg=cfg, now_ms=t0 + 4 * k * 3_600_000, markets=mkts, book_fetcher=lambda s: _tight_book(150.0)
        )
    return cfg


def _blown_basis_tick(tmp_path: Path, cfg: hp.Hip3PaperConfig, now_ms: int, short_mark: float) -> dict:
    # Builder oracles still agree (0 bps divergence) while the short leg's mark runs away: only the basis stop can see it.
    mkts = [_mkt("io", "NVDA", short_mark, 40.0, oracle=150.0), _mkt("xyz", "NVDA", 150.0, 5.0, oracle=150.0)]
    return hp.run_hip3_paper_tick(
        state_dir=tmp_path, cfg=cfg, now_ms=now_ms, markets=mkts, book_fetcher=lambda s: _tight_book(150.0)
    )


def test_hip3_basis_blowout_exits_after_confirm_ticks_with_agreeing_oracles(tmp_path: Path):
    t0 = 1_796_000_000_000
    cfg = _open_nvda_pair(tmp_path, t0)
    hour = 3_600_000
    r1 = _blown_basis_tick(tmp_path, cfg, t0 + 5 * hour, 152.5)  # +166 bps past a ~0 bps entry basis
    pos = r1["state"]["positions"]["NVDA"]
    assert pos["live_oracle_div_bps"] == pytest.approx(0.0)
    assert pos["basis_widen_ticks"] == 1

    r2 = _blown_basis_tick(tmp_path, cfg, t0 + 6 * hour, 152.5)
    assert r2["state"]["positions"] == {}
    assert r2["trades"][0]["exit_reason"] == "basis_blowout"


def test_hip3_extreme_basis_blowout_exits_in_one_tick(tmp_path: Path):
    t0 = 1_796_000_000_000
    cfg = _open_nvda_pair(tmp_path, t0)
    r = _blown_basis_tick(tmp_path, cfg, t0 + 5 * 3_600_000, 155.0)  # +333 bps > 2 x 150 bps
    assert r["state"]["positions"] == {}
    assert r["trades"][0]["exit_reason"] == "basis_blowout"


def test_hip3_basis_widen_counter_resets_and_needs_entry_reference():
    cfg = hp.Hip3PaperConfig()
    pos = {"entry_exec_basis_bps": 220.0, "live_mark_basis_bps": 400.0}
    assert hp._advance_basis_widen(pos, cfg) is False
    assert pos["basis_widen_ticks"] == 1
    pos["live_mark_basis_bps"] = 300.0  # back within 150 bps of entry
    assert hp._advance_basis_widen(pos, cfg) is False
    assert "basis_widen_ticks" not in pos
    assert hp._advance_basis_widen({"live_mark_basis_bps": 900.0}, cfg) is False  # legacy: no entry basis
    assert hp._advance_basis_widen({"entry_exec_basis_bps": 0.0, "live_mark_basis_bps": 900.0}, hp.Hip3PaperConfig(exit_basis_widen_bps=0.0)) is False


def test_hip3_basis_blowout_is_not_shadowed_by_deferred_oracle_exit(tmp_path: Path):
    from dataclasses import replace

    t0 = 1_796_000_000_000
    cfg = replace(_open_nvda_pair(tmp_path, t0), defer_off_hours_soft_exits=True)
    now = t0 + 5 * 3_600_000
    assert hip3.is_hip3_underlying_off_hours("NVDA", now)  # soft oracle exits are deferred
    # 40 bps oracle divergence: above the 35 bps soft exit, below the 87.5 bps extreme cap.
    mkts = [_mkt("io", "NVDA", 156.0, 40.0, oracle=150.6), _mkt("xyz", "NVDA", 150.0, 5.0, oracle=150.0)]
    r = hp.run_hip3_paper_tick(state_dir=tmp_path, cfg=cfg, now_ms=now, markets=mkts, book_fetcher=lambda s: _tight_book(150.0))
    assert r["state"]["positions"] == {}
    assert r["trades"][0]["exit_reason"] == "basis_blowout"


def test_hip3_protective_exit_blocks_reentry_on_any_venue_pair(tmp_path: Path):
    t0 = 1_796_000_000_000
    hour = 3_600_000
    cfg = _open_nvda_pair(tmp_path, t0)
    r = _blown_basis_tick(tmp_path, cfg, t0 + 5 * hour, 155.0)
    assert r["trades"][0]["exit_reason"] == "basis_blowout"
    until = r["state"]["protective_reentry_until_ms"]["NVDA"]
    assert until == t0 + 5 * hour + 24 * hour
    # The dislocation is gone and the spread is clean again: still no re-entry inside the window.
    calm = [_mkt("io", "NVDA", 150.0, 40.0), _mkt("xyz", "NVDA", 150.0, 5.0)]
    for k in (9, 13):
        r = hp.run_hip3_paper_tick(
            state_dir=tmp_path, cfg=cfg, now_ms=t0 + k * hour, markets=calm, book_fetcher=lambda s: _tight_book(150.0)
        )
        assert r["state"]["positions"] == {}
        assert r["gated_stats"]["skipped_protective_cooldown"] == 1
    # After the window the block is dropped from state.
    r = hp.run_hip3_paper_tick(
        state_dir=tmp_path, cfg=cfg, now_ms=until + hour, markets=calm, book_fetcher=lambda s: _tight_book(150.0)
    )
    assert "protective_reentry_until_ms" not in r["state"]
    assert r["gated_stats"]["skipped_protective_cooldown"] == 0


def test_hip3_refuses_entry_into_dislocated_mark_basis(tmp_path: Path):
    t0 = 1_796_000_000_000
    cfg = hp.Hip3PaperConfig(
        min_clean_streak=2, entry_apr_pct=20.0, use_taker_fees=True, use_passive_alo=False, max_payback_hours=48.0,
        block_off_hours_entries=False,
    )
    # Oracles agree and books match the marks, but the short leg sits 200 bps rich: the funding
    # spread is the dislocation itself.
    mkts = [_mkt("io", "NVDA", 153.0, 400.0, oracle=150.0), _mkt("xyz", "NVDA", 150.0, 5.0, oracle=150.0)]

    def book(sym: str):
        return _tight_book(153.0 if sym.startswith("io:") else 150.0)

    def run(state_dir: Path, run_cfg: hp.Hip3PaperConfig) -> dict:
        for k in range(3):
            res = hp.run_hip3_paper_tick(
                state_dir=state_dir, cfg=run_cfg, now_ms=t0 + 4 * k * 3_600_000, markets=mkts, book_fetcher=book
            )
        return res

    from dataclasses import replace

    assert list(run(tmp_path / "uncapped", replace(cfg, max_entry_basis_bps=0.0))["state"]["positions"]) == ["NVDA"]
    r = run(tmp_path / "capped", cfg)
    assert r["state"]["positions"] == {}
    assert r["gated_stats"]["skipped_basis"] >= 1


def test_active_protective_blocks_drop_expired_and_malformed():
    assert hp._active_protective_blocks({"EWY": 200, "MU": 50, "X": "bad"}, 100) == {"EWY": 200}
    assert hp._active_protective_blocks(None, 100) == {}


def _seed_unpaid_hip3_state(
    state_dir: Path,
    *,
    opened_ms: int,
    ewma_12h_apr_pct: float = 25.0,
    ewma_spread_apr_pct: float = -0.16,
    underwater_roe_streak: int = 0,
) -> None:
    import json

    state_dir.mkdir(parents=True, exist_ok=True)
    state = {
        "starting_capital_usd": 50_000.0,
        "cash_usd": 45_000.0,
        "equity_usd": 50_000.0,
        "hwm_equity_usd": 50_000.0,
        "last_tick_ms": opened_ms + 12 * 3_600_000,
        "positions": {
            "NVDA": {
                "base_symbol": "NVDA",
                "short_symbol": "xyz:NVDA",
                "long_symbol": "io:NVDA",
                "short_dex": "xyz",
                "long_dex": "io",
                "leg_notional_usd": 5_000.0,
                "margin_usd": 5_000.0,
                "short_entry_px": 140.0,
                "long_entry_px": 140.0,
                "short_mark_px": 140.0,
                "long_mark_px": 140.0,
                "entry_spread_apr_pct": 25.0,
                "live_spread_apr_pct": ewma_spread_apr_pct,
                "ewma_spread_apr_pct": ewma_spread_apr_pct,
                "ewma_12h_apr_pct": ewma_12h_apr_pct,
                "entry_cost_usd": 10.0,
                "cum_funding_usd": 0.0,
                "payback_achieved": False,
                "opened_ms": opened_ms,
                "hours_held": 12.0,
                "underwater_roe_streak": underwater_roe_streak,
                "est_rt_maker_fee_bps": 1.2,
                "est_rt_taker_fee_bps": 3.6,
            }
        },
        "clean_streaks": {},
        "closed_pairs_count": 0,
    }
    (state_dir / "state.json").write_text(json.dumps(state), encoding="utf-8")


def test_hip3_unpaid_underwater_roe_exits_after_hold_and_confirm(tmp_path: Path) -> None:
    from datetime import datetime, timezone

    # Regular US market hours (Wednesday 16:00 UTC / 11:00 ET)
    t_open = int(datetime(2026, 12, 16, 4, 0, tzinfo=timezone.utc).timestamp() * 1000)
    d = tmp_path / "hip3_unpaid_uw"
    _seed_unpaid_hip3_state(d, opened_ms=t_open, ewma_12h_apr_pct=30.0, ewma_spread_apr_pct=-0.16)
    cfg = hp.Hip3PaperConfig(
        enable_underwater_roe_exit=True,
        payback_funding_only=True,
        reserve_benchmark_apr_pct=7.16,
        defer_off_hours_soft_exits=True,
    )
    mkts = [_mkt("xyz", "NVDA", 140.0, 0.0, oracle=140.0), _mkt("io", "NVDA", 140.0, 0.16, oracle=140.0)]
    book = lambda _sym: _tight_book(140.0)  # noqa: E731

    r1 = hp.run_hip3_paper_tick(state_dir=d, cfg=cfg, now_ms=t_open + 13 * 3_600_000, markets=mkts, book_fetcher=book)
    assert "NVDA" in r1["state"]["positions"]
    assert r1["state"]["positions"]["NVDA"]["underwater_roe_streak"] == 1

    r2 = hp.run_hip3_paper_tick(state_dir=d, cfg=cfg, now_ms=t_open + 14 * 3_600_000, markets=mkts, book_fetcher=book)
    assert r2["state"]["positions"] == {}


def test_hip3_off_hours_preserves_streak_and_bypasses_after_24h_above_minus_2(tmp_path: Path) -> None:
    from datetime import datetime, timezone

    # Saturday 15:00 UTC -> US_WEEKEND (off-hours)
    t_open = int(datetime(2026, 12, 18, 15, 0, tzinfo=timezone.utc).timestamp() * 1000)
    d = tmp_path / "hip3_offhours"
    _seed_unpaid_hip3_state(d, opened_ms=t_open, ewma_12h_apr_pct=-0.16, ewma_spread_apr_pct=-0.16, underwater_roe_streak=1)
    cfg = hp.Hip3PaperConfig(
        enable_underwater_roe_exit=True,
        payback_funding_only=True,
        reserve_benchmark_apr_pct=7.16,
        defer_off_hours_soft_exits=True,
    )
    mkts = [_mkt("xyz", "NVDA", 140.0, 0.0, oracle=140.0), _mkt("io", "NVDA", 140.0, 0.16, oracle=140.0)]
    book = lambda _sym: _tight_book(140.0)  # noqa: E731

    # At 18h held (< 24h bypass) during weekend: streak MUST be preserved (not wiped to 0!)
    r_wait = hp.run_hip3_paper_tick(state_dir=d, cfg=cfg, now_ms=t_open + 18 * 3_600_000, markets=mkts, book_fetcher=book)
    assert "NVDA" in r_wait["state"]["positions"]
    assert r_wait["state"]["positions"]["NVDA"]["underwater_roe_streak"] == 1

    # At 25h held (>= 24h bypass) during weekend: exits even though live_apr = -0.16% (> -2.0%)
    r_exit = hp.run_hip3_paper_tick(state_dir=d, cfg=cfg, now_ms=t_open + 25 * 3_600_000, markets=mkts, book_fetcher=book)
    assert r_exit["state"]["positions"] == {}
