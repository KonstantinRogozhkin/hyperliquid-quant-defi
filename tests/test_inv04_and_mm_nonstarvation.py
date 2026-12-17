"""Regression tests for post-caaf358 live doctor fixes:

1. INV-04 (NEGATIVE_EXCESS_ROE_OPEN_POS) prevention on soft-persistence starter entries
   in ``hl_cross_dex_paper`` and ``hl_cex_dex_paper`` (strict Tier-0 ROE floor).
2. MM_UNIVERSE_STARVATION (7/7 coins paused) prevention in ``domain.mm_universe`` and
   ``hl_mm_avellaneda_stoikov.run_mm_paper_queue_tick`` via liquid non-toxic HIP-3 Growth fallbacks.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from hl_quant import cross_dex_scanner as cds
from hl_quant import hl_cex_dex_paper as cxdp
from hl_quant import hl_cross_dex_paper as cdp
from hl_quant.alpha.mm import ASParams
from hl_quant.diagnostics.mm import build_mm_diagnostics_payload
from hl_quant.diagnostics.standards import compute_capital_efficiency
from hl_quant.apps.mm_universe import resolve_unified_mm_universe
from hl_quant.domain import (
    EligibilityPolicy,
    InstrumentRegistry,
    InstrumentSpec,
)
from hl_quant.domain.mm_universe import DEFAULT_LIQUID_HIP3_GROWTH_FALLBACKS
from hl_quant.hl_mm_avellaneda_stoikov import run_mm_paper_queue_tick


def _quote(
    dex: str,
    coin: str,
    raw: str,
    mark: float,
    apr: float,
    *,
    vol: float = 20_000_000.0,
    oi: float = 50_000_000.0,
) -> cds.DexMarketQuote:
    return cds.DexMarketQuote(
        dex=dex,
        coin=coin,
        raw_symbol=raw,
        mark_px=mark,
        oracle_px=mark,
        funding_rate_h=apr / (cds.HOURS_PER_YEAR * 100.0),
        funding_apr_pct=apr,
        day_vol_usd=vol,
        oi_usd=oi,
        spread_bps=1.0,
    )


def _deep_tight_book(mid: float) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
    qty = max(1_000.0, 200_000.0 / max(mid, 1e-6))
    return [(mid * 0.9999, qty)], [(mid * 1.0001, qty)]


def _make_hip3_registry(*, blacklisted: tuple[str, ...] = ()) -> InstrumentRegistry:
    policy = EligibilityPolicy(
        min_oi_usd=5_000_000.0,
        min_day_vol_usd=5_000_000.0,
        max_impact_spread_bps=12.0,
        require_impact_spread=True,
        blacklist=frozenset(blacklisted),
    )
    reg = InstrumentRegistry(default_policy=policy)
    for coin in (
        "io:OAI",
        "io:NBIS",
        "xyz:SOXS",
        "xyz:KIOXIA",
        "io:SKHX",
        "io:DRAM",
        "io:ANTH",
        *DEFAULT_LIQUID_HIP3_GROWTH_FALLBACKS,
    ):
        reg.register(
            InstrumentSpec(
                symbol=coin,
                dex=coin.split(":", 1)[0],
                base_symbol=coin.split(":", 1)[1],
                is_crypto_dvol_sensitive=False,
                is_us_equity=coin.startswith("xyz:"),
                growth_mode=True,
                deployer_fee_scale=1.0,
                maker_fee_bps=0.30,
                taker_fee_bps=0.90,
                only_isolated=True,
                sz_decimals=2,
                max_leverage=20,
                oi_usd=15_000_000.0,
                day_vol_usd=25_000_000.0,
                impact_spread_bps=3.0,
                is_eligible=True,
            )
        )
    return reg


# ---------------------------------------------------------------------------
# 1. INV-04 Soft-Persistence Starter Tier-0 ROE Floor (Cross-DEX & CEX x DEX)
# ---------------------------------------------------------------------------


def test_inv04_cross_dex_soft_persistence_rejects_sub_tier0_and_accepts_strong_roe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("HL_ENABLE_SOFT_PERSISTENCE_ENTRY", raising=False)
    t0 = 1_795_700_000_000

    # Leverage=1.0 locks 2x leg_notional -> locked_roe_pct = 0.5 * spread_apr.
    # WLD & STRK at 6.34% nominal spread earn 3.17% locked ROE < max(6.89%, 7.0%) -> MUST reject!
    # ETH at 44.0% nominal spread earns 22.0% locked ROE >= 7.0% -> MUST accept!
    cfg = cdp.CrossDexPaperConfig(
        starting_capital_usd=50_000.0,
        slot_notional_usd=5_000.0,
        per_leg_leverage=1.0,
        entry_apr_pct=4.0,
        min_persistence_ticks=2,
        enable_basis_carry_combo=False,
        use_passive_alo=True,
        use_hl_maker_fee=True,
        max_breakeven_hours=72.0,
        idle_cash_lending_apr_pct=6.89,
    )
    hl_q = {
        "WLD": _quote("hyperliquid", "WLD", "WLD", 5.0, 6.34),
        "STRK": _quote("hyperliquid", "STRK", "STRK", 1.0, 6.34),
        "ETH": _quote("hyperliquid", "ETH", "ETH", 2000.0, 44.0),
    }
    lt_q = {
        "WLD": _quote("lighter", "WLD", "WLD", 5.0, 0.0),
        "STRK": _quote("lighter", "STRK", "STRK", 1.0, 0.0),
        "ETH": _quote("lighter", "ETH", "ETH", 2000.0, 0.0),
    }

    def fake_book(_dex: str, sym: str):
        px_map = {"WLD": 5.0, "STRK": 1.0, "ETH": 2000.0}
        return _deep_tight_book(px_map.get(sym, 100.0))

    with httpx.Client() as client:
        res = cdp.run_cross_dex_paper_tick(
            client,
            state_dir=tmp_path / "xdex",
            cfg=cfg,
            now_ms=t0,
            hl_quotes=hl_q,
            lighter_quotes=lt_q,
            book_fetcher=fake_book,
            enable_soft_persistence_entry=True,
        )

    positions = res["state"]["positions"]
    assert "WLD" not in positions
    assert "STRK" not in positions
    assert list(positions.keys()) == ["ETH"]
    eth_pos = positions["ETH"]
    assert eth_pos["entry_mode"] == "soft_persistence_starter"
    assert eth_pos["slot_scale"] == pytest.approx(0.35)

    # Confirm INV-04 capital efficiency is strictly positive vs 6.89% Tier-0
    ce = compute_capital_efficiency(
        notional_usd=eth_pos["leg_notional_usd"],
        locked_spot_usd=0.0,
        locked_margin_usd=eth_pos["margin_locked_usd"],
        nominal_apr_pct=eth_pos["live_spread_apr_pct"],
        benchmark_tier0_apr_pct=6.89,
    )
    assert ce["gross_roe_on_locked_pct"] == pytest.approx(22.0, rel=1e-3)
    assert ce["excess_roe_vs_tier0_pct"] > 0.0

    # Verify explicit soft_persistence_below_tier0_roe gate rejection recorded for WLD & STRK
    rej_events = res["state"]["recent_gate_rejections"]
    wld_rej = [e for e in rej_events if e.get("symbol") == "WLD"]
    strk_rej = [e for e in rej_events if e.get("symbol") == "STRK"]
    assert wld_rej and "soft_persistence_below_tier0_roe" in str(wld_rej[0].get("detail"))
    assert strk_rej and "soft_persistence_below_tier0_roe" in str(strk_rej[0].get("detail"))

    # Higher live Tier-0 (11.15%) also rejects 9.0% locked ROE (18.0% spread @ 1x lev)
    cfg_high_t0 = cdp.CrossDexPaperConfig(
        starting_capital_usd=50_000.0,
        slot_notional_usd=5_000.0,
        per_leg_leverage=1.0,
        entry_apr_pct=4.0,
        min_persistence_ticks=2,
        enable_basis_carry_combo=False,
        use_passive_alo=True,
        use_hl_maker_fee=True,
        max_breakeven_hours=72.0,
        idle_cash_lending_apr_pct=11.15,
    )
    with httpx.Client() as client:
        res_hi = cdp.run_cross_dex_paper_tick(
            client,
            state_dir=tmp_path / "xdex_hi",
            cfg=cfg_high_t0,
            now_ms=t0,
            hl_quotes={
                "MID": _quote("hyperliquid", "MID", "MID", 10.0, 18.0),  # 9.0% locked ROE < 11.15%
                "ETH": _quote("hyperliquid", "ETH", "ETH", 2000.0, 44.0),  # 22.0% locked ROE >= 11.15%
            },
            lighter_quotes={
                "MID": _quote("lighter", "MID", "MID", 10.0, 0.0),
                "ETH": _quote("lighter", "ETH", "ETH", 2000.0, 0.0),
            },
            book_fetcher=fake_book,
            enable_soft_persistence_entry=True,
        )
    assert list(res_hi["state"]["positions"].keys()) == ["ETH"]
    assert "MID" not in res_hi["state"]["positions"]


def test_inv04_cex_dex_soft_persistence_rejects_sub_tier0_and_accepts_strong_roe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("HL_ENABLE_SOFT_PERSISTENCE_ENTRY", raising=False)
    t0 = 1_795_700_000_000

    # Leverage=2.0 locks 1.0x leg_notional -> locked_roe_pct == spread_apr.
    # WLD at 3.17% locked ROE < max(6.89%, 7.0%) -> MUST reject!
    # SOL at 22.0% locked ROE >= 7.0% -> MUST accept!
    cfg = cxdp.CexDexPaperConfig(
        starting_capital_usd=100_000.0,
        slot_notional_usd=8_000.0,
        per_leg_leverage=2.0,
        entry_apr_pct=2.0,
        min_persistence_ticks=2,
        use_passive_alo=True,
        use_hl_maker_fee=True,
        use_maker_fees=True,
        max_payback_hours=72.0,
        min_half_life_to_breakeven_ratio=0.0,
        idle_cash_lending_apr_pct=6.89,
    )
    hl_q = {
        "WLD": _quote("hyperliquid", "WLD", "WLD", 5.0, 5.17),
        "SOL": _quote("hyperliquid", "SOL", "SOL", 100.0, 24.0),
    }
    cex_q = {
        "okx": {
            "WLD": _quote("okx", "WLD", "WLD-USDT-SWAP", 5.0, 2.0),   # 3.17% locked ROE
            "SOL": _quote("okx", "SOL", "SOL-USDT-SWAP", 100.0, 2.0),  # 22.0% locked ROE
        },
        "bybit": {},
        "binance": {},
    }

    def fake_book(_venue: str, sym: str, *_extra):
        return _deep_tight_book(5.0 if "WLD" in sym else 100.0)

    res = cxdp.run_cex_dex_paper_tick(
        state_dir=tmp_path / "cexdex",
        cfg=cfg,
        now_ms=t0,
        hl_quotes=hl_q,
        cex_quotes_by_venue=cex_q,
        book_fetcher=fake_book,
        enable_soft_persistence_entry=True,
    )

    positions = res["state"]["positions"]
    assert "WLD" not in positions
    assert list(positions.keys()) == ["SOL"]
    sol_pos = positions["SOL"]
    assert sol_pos["entry_mode"] == "soft_persistence_starter"
    assert sol_pos["slot_scale"] == pytest.approx(0.35)

    ce = compute_capital_efficiency(
        notional_usd=sol_pos["leg_notional_usd"],
        locked_spot_usd=0.0,
        locked_margin_usd=sol_pos["margin_locked_usd"],
        nominal_apr_pct=sol_pos["live_spread_apr_pct"],
        benchmark_tier0_apr_pct=6.89,
    )
    assert ce["gross_roe_on_locked_pct"] == pytest.approx(22.0, rel=1e-3)
    assert ce["excess_roe_vs_tier0_pct"] > 0.0

    wld_rej = [e for e in res["state"]["recent_gate_rejections"] if e.get("symbol") == "WLD"]
    assert wld_rej and "soft_persistence_below_tier0_roe" in str(wld_rej[0].get("detail"))

    # Higher live Tier-0 (11.15%) also rejects 9.0% locked ROE while accepting 22.0%
    cfg_hi = cxdp.CexDexPaperConfig(
        starting_capital_usd=100_000.0,
        slot_notional_usd=8_000.0,
        per_leg_leverage=2.0,
        entry_apr_pct=2.0,
        min_persistence_ticks=2,
        use_passive_alo=True,
        use_hl_maker_fee=True,
        use_maker_fees=True,
        max_payback_hours=72.0,
        min_half_life_to_breakeven_ratio=0.0,
        idle_cash_lending_apr_pct=11.15,
    )
    res_hi = cxdp.run_cex_dex_paper_tick(
        state_dir=tmp_path / "cexdex_hi",
        cfg=cfg_hi,
        now_ms=t0,
        hl_quotes={
            "MID": _quote("hyperliquid", "MID", "MID", 10.0, 11.0),
            "SOL": _quote("hyperliquid", "SOL", "SOL", 100.0, 24.0),
        },
        cex_quotes_by_venue={
            "okx": {
                "MID": _quote("okx", "MID", "MID-USDT-SWAP", 10.0, 2.0),   # 9.0% locked ROE < 11.15%
                "SOL": _quote("okx", "SOL", "SOL-USDT-SWAP", 100.0, 2.0),  # 22.0% locked ROE >= 11.15%
            },
            "bybit": {},
            "binance": {},
        },
        book_fetcher=lambda _v, sym, *_a: _deep_tight_book(10.0 if "MID" in sym else 100.0),
        enable_soft_persistence_entry=True,
    )
    assert list(res_hi["state"]["positions"].keys()) == ["SOL"]
    assert "MID" not in res_hi["state"]["positions"]


# ---------------------------------------------------------------------------
# 2. MM_UNIVERSE_STARVATION Prevention: Unified Universe & Paper Queue Backfill
# ---------------------------------------------------------------------------


def test_resolve_unified_mm_universe_backfills_liquid_fallbacks_without_readmitting_toxic_or_blacklisted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("HL_MM_LIQUID_FALLBACK_ENABLED", raising=False)
    toxic_micro_caps = (
        "io:OAI",
        "io:NBIS",
        "xyz:SOXS",
        "xyz:KIOXIA",
        "io:SKHX",
        "io:DRAM",
        "io:ANTH",
    )

    cal_dir = tmp_path / "hl_mm_calibration"
    cal_dir.mkdir(parents=True, exist_ok=True)
    (cal_dir / "calibration.json").write_text(
        json.dumps(
            {
                c: {"calibration_ok": True, "r2_fit": 0.90, "implied_min_half_spread_bps": 2.2}
                for c in toxic_micro_caps
            }
        ),
        encoding="utf-8",
    )

    pq_dir = tmp_path / "hl_mm_paper_queue"
    pq_dir.mkdir(parents=True, exist_ok=True)
    # All 7 calibrated micro-caps + xyz:NVDA (one of the default fallbacks) are toxic-evicted
    summaries: dict[str, Any] = {
        c: {
            "coin": c,
            "fills_count": 4,
            "adverse_fills_count": 4,
            "vw_markout_1s_bps": 2.0,
            "vw_markout_60s_bps": -28.0,
        }
        for c in (*toxic_micro_caps, "xyz:NVDA")
    }
    (pq_dir / "summary.json").write_text(
        json.dumps({"active_universe": list(toxic_micro_caps), "summaries": summaries}),
        encoding="utf-8",
    )

    # Also blacklist xyz:TSLA in registry -> backfill MUST skip xyz:NVDA (toxic) and xyz:TSLA (blacklisted)
    reg = _make_hip3_registry(blacklisted=("xyz:TSLA",))

    # 1. Default (opt-in off) preserves backward compatibility -> []
    res_off = resolve_unified_mm_universe(tmp_path, reg, max_coins=6)
    assert res_off.selected_coins == []
    assert "xyz:NVDA" in res_off.evicted_toxic_coins
    for c in toxic_micro_caps:
        assert c in res_off.evicted_toxic_coins

    # 2. supplement_liquid_fallbacks=True backfills >= 2 non-toxic, non-blacklisted HIP-3 Growth coins
    res_on = resolve_unified_mm_universe(
        tmp_path,
        reg,
        max_coins=6,
        min_active_coins=2,
        supplement_liquid_fallbacks=True,
    )
    assert res_on.selected_coins == ["xyz:SP500", "xyz:XYZ100"]
    assert "xyz:NVDA" not in res_on.selected_coins
    assert "xyz:TSLA" not in res_on.selected_coins
    assert "xyz:TSLA" in res_on.registry_filtered_out
    for c in toxic_micro_caps:
        assert c not in res_on.selected_coins

    # 3. Env toggle HL_MM_LIQUID_FALLBACK_ENABLED=true also enables backfill
    monkeypatch.setenv("HL_MM_LIQUID_FALLBACK_ENABLED", "true")
    res_env = resolve_unified_mm_universe(tmp_path, reg, max_coins=6, min_active_coins=3)
    assert res_env.selected_coins == ["xyz:SP500", "xyz:XYZ100", "xyz:SILVER"]


def test_run_mm_paper_queue_tick_prevents_7_of_7_starvation_via_liquid_hip3_fallbacks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    toxic_micro_caps = (
        "io:OAI",
        "io:NBIS",
        "xyz:SOXS",
        "xyz:KIOXIA",
        "io:SKHX",
        "io:DRAM",
        "io:ANTH",
    )
    t0 = 1_750_000_000_000

    out_dir = tmp_path / "hl_mm_paper_queue"
    out_dir.mkdir(parents=True, exist_ok=True)
    # All 7 micro-cap coins + xyz:NVDA have toxic 60s markout so all 7 get evicted and xyz:NVDA MUST NOT be re-admitted
    initial_summaries: dict[str, Any] = {
        c: {
            "coin": c,
            "fills_count": 4,
            "adverse_fills_count": 4,
            "vw_markout_1s_bps": 2.5,
            "vw_markout_5s_bps": -10.0,
            "vw_markout_60s_bps": -35.0,
            "last_mid_px": 25.0,
            "inventory_usd": 0.0,
            "observed_at_ms": t0,
        }
        for c in (*toxic_micro_caps, "xyz:NVDA")
    }
    (out_dir / "summary.json").write_text(
        json.dumps(
            {
                "observed_at_ms": t0,
                "active_universe": list(toxic_micro_caps),
                "summaries": initial_summaries,
            }
        ),
        encoding="utf-8",
    )

    # Provide snapshots for the 7 toxic micro-caps + liquid fallbacks:
    # - xyz:NVDA: toxic in summaries -> MUST be skipped!
    # - xyz:TSLA: healthy 6 bps full spread (3 bps half-spread) -> BACKFILLED!
    # - xyz:SP500: compressed 0.2 bps full spread -> skipped (unhealthy spread)!
    # - xyz:XYZ100: healthy 6 bps full spread (3 bps half-spread) -> BACKFILLED!
    snaps: dict[str, tuple[list[tuple[float, float]], list[tuple[float, float]]]] = {
        c: ([(24.99, 100.0)], [(25.01, 100.0)]) for c in toxic_micro_caps
    }
    snaps["xyz:NVDA"] = ([(99.97, 50.0)], [(100.03, 50.0)])
    snaps["xyz:TSLA"] = ([(199.94, 50.0)], [(200.06, 50.0)])
    snaps["xyz:SP500"] = ([(5000.00, 50.0)], [(5000.10, 50.0)])  # 0.2 bps compressed spread
    snaps["xyz:XYZ100"] = ([(99.97, 50.0)], [(100.03, 50.0)])

    params = ASParams(
        hip3_growth_mode=True,
        hip3_growth_only=True,
        require_fresh_calibration=True,
        min_edge_bps=2.0,
        min_half_spread_bps=3.0,
    )
    monkeypatch.setenv("HL_MM_TOXIC_EVICTION_ENABLED", "true")

    res = run_mm_paper_queue_tick(
        tmp_path,
        coins=toxic_micro_caps,
        snapshots=snaps,
        params=params,
        now_ms=t0 + 20_000,
        out_subdir="hl_mm_paper_queue",
    )

    # All 7 toxic micro-cap coins are evicted & excluded from active_universe
    for c in toxic_micro_caps:
        assert c in res["toxic_evicted_coins"]
        assert c not in res["active_universe"]
        assert res["summaries"][c]["paused"] is True

    # xyz:NVDA (toxic) and xyz:SP500 (compressed spread) were NOT admitted
    assert "xyz:NVDA" not in res["active_universe"]
    assert "xyz:SP500" not in res["active_universe"]

    # Backfilled 2 healthy liquid HIP-3 Growth fallbacks actively quoting
    assert res["active_universe"] == ["xyz:TSLA", "xyz:XYZ100"]
    assert res["summaries"]["xyz:TSLA"]["paused"] is False
    assert res["summaries"]["xyz:XYZ100"]["paused"] is False

    # Doctor MM diagnostics confirm starvation is eliminated (0/2 paused instead of 7/7)
    mm_diag = build_mm_diagnostics_payload(tmp_path)
    assert mm_diag["active_coins_count"] == 2
    assert mm_diag["paused_coins_count"] == 0
    assert mm_diag["active_quoting_ratio"] == pytest.approx(1.0)
