"""Regressions for the XS and promoted-pool findings of the audit of 25 December 2026."""

from __future__ import annotations

import numpy as np
import pytest

from hl_quant.alpha.xsec.projection import _project_dollar_and_beta_neutral

# --------------------------------------------------------------------- neutral projection under tight caps


def _basket(seed: int, n: int = 18) -> tuple[dict[str, float], dict[str, float]]:
    rng = np.random.default_rng(seed)
    coins = ["BTC", *(f"C{i:02d}" for i in range(n - 1))]
    raw = dict(zip(coins, rng.normal(size=n).tolist(), strict=True))
    betas = dict(zip(coins, [1.0, *rng.uniform(0.6, 1.6, size=n - 1).tolist()], strict=True))
    return raw, betas


def _project(raw: dict[str, float], betas: dict[str, float], caps: dict[str, float]) -> dict[str, float]:
    out = _project_dollar_and_beta_neutral(
        raw,
        betas,
        target_gross=1.5,
        max_single_weight=0.12,
        btc_beta_neutralize=True,
        allow_btc_hedge=True,
        per_coin_caps=caps,
    )
    assert abs(sum(out.values())) < 1e-4
    assert abs(sum(w * betas[c] for c, w in out.items())) < 1e-4
    assert all(abs(w) <= caps[c] + 1e-9 for c, w in out.items())
    return out


def _gross(weights: dict[str, float]) -> float:
    return sum(abs(w) for w in weights.values())


@pytest.mark.parametrize("seed", range(8))
def test_one_tight_leg_does_not_shrink_the_whole_book(seed: int) -> None:
    raw, betas = _basket(seed)
    caps = dict(zip(raw, np.random.default_rng(100 + seed).uniform(0.04, 0.12, size=len(raw)).tolist(), strict=True))
    full = _gross(_project(raw, betas, caps))
    for tight in raw.keys() - {"BTC"}:
        # The leg goes, and at most as much on the other side of the book: under a fifth of it.
        assert _gross(_project(raw, betas, {**caps, tight: 0.005})) > 0.8 * full, tight


@pytest.mark.parametrize("seed", range(8))
def test_a_coin_with_no_room_gets_no_weight(seed: int) -> None:
    raw, betas = _basket(seed, n=8)
    out = _project(raw, betas, {**dict.fromkeys(raw, 0.13), "C03": 0.0})
    assert "C03" not in out
