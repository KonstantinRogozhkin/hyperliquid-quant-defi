"""Regressions for the XS and promoted-pool findings of the audit of 25 December 2026."""

from __future__ import annotations

from dataclasses import asdict
import importlib
import os
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from hl_quant import hl_xs_meta_combiner as xmc
from hl_quant.alpha.xsec.config import XSecAlphaConfig
from hl_quant.alpha.xsec.projection import _project_dollar_and_beta_neutral
from hl_quant.apps.xsec.book_params import BOOK_PARAMS
from hl_quant.common.config_loader import load_scheduler_param_defaults
from hl_quant.hl_diagnostics_doctor import compute_config_hash
from hl_quant.live_stop_watch import book_config
from hl_quant.scheduling.specs import build_job_specs

REPO = Path(__file__).resolve().parents[1]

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


# --------------------------------------------------------------------- one set of scheduler parameters for the books

BOOK_JOBS = {
    "xsec_alpha_paper": ("run_hl_xsec_alpha_paper_tick", "hl_quant.hl_xsec_alpha_paper", "run_xsec_alpha_paper_tick"),
    "xs_funding_shock_paper": (
        "run_hl_xs_funding_shock_paper_tick",
        "hl_quant.hl_xs_funding_shock_paper",
        "run_xs_funding_shock_paper_tick",
    ),
    "xs_session_vol_paper": (
        "run_hl_xs_session_vol_paper_tick",
        "hl_quant.hl_xs_session_vol_paper",
        "run_xs_session_vol_paper_tick",
    ),
    "xs_clv_pressure_paper": (
        "run_hl_xs_clv_pressure_paper_tick",
        "hl_quant.hl_xs_clv_pressure_paper",
        "run_xs_clv_pressure_paper_tick",
    ),
    "xs_funding_vr_paper": (
        "run_hl_xs_funding_vr_paper_tick",
        "hl_quant.hl_xs_funding_vr_paper",
        "run_xs_funding_vr_paper_tick",
    ),
    "promoted_alpha_pool_paper": (
        "run_hl_promoted_alpha_pool_tick",
        "hl_quant.hl_promoted_alpha_pool_paper",
        "run_promoted_alpha_pool_paper_tick",
    ),
}
ALL_SPECS = (*xmc.XS_SLEEVE_SPECS, xmc.PROMOTED_POOL_SLEEVE_SPEC)


class _Captured(Exception):
    pass


def _standalone_job_config(sid: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> XSecAlphaConfig:
    """The config the standalone job builds from its real argv."""
    script, module, runner = BOOK_JOBS[sid]
    seen: list[XSecAlphaConfig] = []

    def capture(*_args: object, cfg: XSecAlphaConfig, **_kwargs: object) -> None:
        seen.append(cfg)
        raise _Captured

    monkeypatch.setattr(importlib.import_module(module), runner, capture)
    argv = {j.name: j for j in build_job_specs()}[sid].build_command(REPO, tmp_path, False)
    result = CliRunner().invoke(importlib.import_module(f"scripts.analytics.{script}").app, argv[2:])
    assert isinstance(result.exception, _Captured), result.output
    return seen[0]


@pytest.mark.parametrize("sid", sorted(BOOK_JOBS))
def test_combiner_and_standalone_job_build_the_same_config(
    sid: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for key in [k for k in os.environ if k.startswith("HL_")]:
        monkeypatch.delenv(key)
    combiner = xmc._build_sleeve_configs(None, specs=ALL_SPECS)
    assert compute_config_hash(asdict(combiner[sid])) == compute_config_hash(
        asdict(_standalone_job_config(sid, tmp_path, monkeypatch))
    )
    # Every parameter reaches the running book from the environment, and both builders read it alike.
    for step, (field, name) in enumerate(BOOK_PARAMS[sid].items()):
        value = 1.01 + step / 100
        monkeypatch.setenv(name, str(value))
        assert getattr(xmc._build_sleeve_configs(None, specs=ALL_SPECS)[sid], field) == value, name
        assert getattr(_standalone_job_config(sid, tmp_path, monkeypatch), field) == value, name


def test_book_params_come_from_the_versioned_profile() -> None:
    names = {name for params in BOOK_PARAMS.values() for name in params.values()}
    in_code = {f"HL_XSEC_ALPHA_{gate}" for gate in ("MIN_OI_USD", "MIN_VOL_USD", "MAX_IMPACT_BPS")}
    profile = {n for n in load_scheduler_param_defaults() if n.startswith(("HL_XS", "HL_PROMOTED_POOL"))}
    assert names - in_code == profile


def test_stop_tick_and_stop_watch_use_the_combiner_config(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HL_XS_FSHOCK_MAX_IMPACT_BPS", "11")
    combiner = xmc._build_sleeve_configs(None)["xs_funding_shock_paper"]
    assert combiner.max_impact_spread_bps == 11.0
    assert book_config("xs_funding_shock_paper") == combiner


def test_a_parameter_that_is_not_a_number_stops_the_tick(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HL_XS_CLV_GROSS_LEV", "1,25")
    with pytest.raises(ValueError, match="HL_XS_CLV_GROSS_LEV"):
        xmc._build_sleeve_configs(None)
