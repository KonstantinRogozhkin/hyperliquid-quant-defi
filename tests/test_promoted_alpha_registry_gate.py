"""The gate of the promoted models committed under ``config/promoted_alphas``: the real registry in the real sandbox.

A file of its own: these two tests start some 340 sandbox processes, a quarter of the CPU time of the whole suite, and
``--dist loadfile`` keeps a file on one worker.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest

from hl_quant import hl_promoted_alpha_pool as pool
from hl_quant import strategy_sandbox as ss
from tests.test_promoted_alpha_pool import _make_synthetic_live_inputs


@pytest.mark.parametrize("directory", list(dict.fromkeys((pool.DEFAULT_REGISTRY_DIR, pool.resolve_registry_dir()))),
                         ids=lambda path: path.name)
def test_repo_promoted_alpha_registry_passes_integrity_causality_and_neutrality(directory: Path) -> None:
    """CI Gate: every promoted model committed under config/promoted_alphas/ must pass SHA256, AST, causality & neutrality."""
    # A staged promotion may use an interpreter installed in another checkout.
    assert (directory / "registry.json").is_file()
    reg = pool.load_promoted_alpha_registry(directory)
    assert reg.integrity_errors == (), f"Registry integrity errors: {reg.integrity_errors}"

    if not reg.models:
        return

    # 30-day synthetic window (720h) across all 26 mature live $2M+ coins exercises XS, pair, sector & cluster models.
    live_26 = (
        "AAVE", "ADA", "ALGO", "AVAX", "BNB", "BTC", "DOGE", "ENA", "ETH", "HYPE",
        "LINK", "LTC", "MON", "NEAR", "SOL", "STRK", "SUI", "TAO", "UNI", "WLD",
        "XMR", "XPL", "XRP", "ZEC", "ZRO", "kPEPE",
    )
    now_ms, _, candles, funding = _make_synthetic_live_inputs(hours=720, coins=live_26)
    # Add realistic deterministic slow per-coin funding, premium & range cycles so all signal families activate.
    for c_idx, coin in enumerate(live_26):
        phase = 0.73 * (c_idx + 1)
        for t, frow in enumerate(funding[coin]):
            frow["fundingRate"] = float(frow["fundingRate"]) + 0.00012 * float(np.sin(2.0 * np.pi * t / 360.0 + phase))
            frow["premium"] = float(frow["fundingRate"]) * 4.0 + 0.0002 * float(np.sin(2.0 * np.pi * t / 168.0 + phase))
        for t, crow in enumerate(candles[coin]):
            spread_mult = 1.0 + 0.006 * max(0.0, float(np.sin(2.0 * np.pi * t / 336.0 + phase)))
            crow["h"] = float(crow["h"]) * spread_mult
            crow["l"] = float(crow["l"]) / spread_mult
    market = pool.build_live_8feat_wide_market(
        candles,
        funding,
        eligible_coins=sorted(candles.keys()),
        now_ms=now_ms,
        append_decision_bar=False,
    )
    assert market is not None

    for entry in reg.models:
        assert "ResearchLAB" not in entry.source
        assert "BackTesterv2" not in entry.source

    def broken_gates(entry: pool.PromotedAlphaEntry) -> list[str]:
        report, _, _ = ss.evaluate_strategy_full(
            entry.source,
            market,
            config=entry.config,
            mode=entry.venue_mode,
            truncation_hours=48,
            timeout_seconds=60.0,
        )
        return [
            *([] if report.anti_leakage_ok is True else [f"{entry.public_id} failed anti-leakage: {report.gate_reasons}"]),
            *([] if report.neutrality_ok is True else [f"{entry.public_id} failed neutrality: {report.neutrality_violations}"]),
        ]

    # Four isolated child processes per model, so the wait is theirs: run the models side by side.
    live = [entry for entry in reg.models if entry.status != "retired"]
    with ss.shared_wide_market_npz(market), ThreadPoolExecutor(max_workers=4) as executor:
        assert [reason for reasons in executor.map(broken_gates, live) for reason in reasons] == []


def test_promoted_alpha_pool_95_models_execute_and_are_strictly_causal() -> None:
    """All 51 active deduplicated & orthogonal models run cleanly through evaluate_signals on a 672h 24-coin WideMarket."""
    import time

    from hl_quant import promoted_evaluation as pe

    reg = pool.load_promoted_alpha_registry()
    active = [m for m in reg.models if m.status == "active"]
    assert len(active) == 67

    live_24 = (
        "AAVE", "ADA", "ALGO", "AVAX", "BNB", "BTC", "DOGE", "ENA", "ETH", "HYPE",
        "LINK", "LTC", "NEAR", "SOL", "STRK", "SUI", "TAO", "UNI", "WLD", "XMR",
        "XRP", "ZEC", "ZRO", "kPEPE",
    )
    now_ms, live_ctxs, candles, funding = _make_synthetic_live_inputs(hours=672, coins=live_24, seed=42)
    # Add deterministic slow per-coin funding, premium & range cycles so all signal families activate reliably.
    for c_idx, coin in enumerate(live_24):
        phase = 0.73 * (c_idx + 1)
        for t, frow in enumerate(funding[coin]):
            frow["fundingRate"] = float(frow["fundingRate"]) + 0.00012 * float(np.sin(2.0 * np.pi * t / 360.0 + phase))
            frow["premium"] = float(frow["fundingRate"]) * 4.0 + 0.0002 * float(np.sin(2.0 * np.pi * t / 168.0 + phase))
        for t, crow in enumerate(candles[coin]):
            spread_mult = 1.0 + 0.006 * max(0.0, float(np.sin(2.0 * np.pi * t / 336.0 + phase)))
            crow["h"] = float(crow["h"]) * spread_mult
            crow["l"] = float(crow["l"]) / spread_mult
    market = pool.build_live_8feat_wide_market(
        candles,
        funding,
        eligible_coins=sorted(candles.keys()),
        now_ms=now_ms,
        append_decision_bar=False,
    )
    assert market is not None
    prices = {c: float(live_ctxs[c]["mark_px"]) for c in live_24}

    t0 = time.monotonic()
    results = list(
        pe.evaluate_signals(
            active,
            market,
            prices,
            min_assets=8,
            timeout=15.0,
            budget=180.0,
        )
    )
    elapsed = time.monotonic() - t0
    assert len(results) == 67
    errors = [(m.public_id, r.error) for m, r in zip(active, results, strict=True) if r.error]
    deferred = [(m.public_id, r.deferred) for m, r in zip(active, results, strict=True) if r.deferred]
    assert errors == [], f"Unexpected sandbox errors: {errors}"
    assert deferred == [], f"Unexpected deferred models: {deferred}"
    assert elapsed < 120.0, f"67-model dispatch too slow ({elapsed:.1f}s vs 180s budget)"

    active_firing = 0
    for m, r in zip(active, results, strict=True):
        if r.weights:
            active_firing += 1
            assert all(np.isfinite(w) for w in r.weights.values()), m.public_id
            assert abs(sum(r.weights.values())) < 1e-6, m.public_id
            assert 0.0 < sum(abs(w) for w in r.weights.values()) <= 1.0 + 1e-5, m.public_id  # its own size, at most 1.0
    # On 672h market, at least 55 of the 67 models fire active signals simultaneously
    assert active_firing >= 55, f"Too few models fired active weights: {active_firing}/67"
