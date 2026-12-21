"""The live fund's policy is its YAML file, held to safety ceilings that only code can raise.

``config/portfolios/autopilot.yaml`` sets the allocator and every limit of the live paper fund; the hourly tick
(``run_hl_autopilot_tick.py``) and the minute risk watch (``check_paper_book``) both read it through
``primary_policy``. Any portfolio file above a ceiling in ``SAFETY_CEILINGS`` / ``MAX_ACTIVE_SLEEVE_WEIGHT`` is
rejected with ``PortfolioConfigError``, never clipped, and the fund does not tick on it.
"""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import pytest
import yaml
from typer.testing import CliRunner

from hl_quant import hl_autopilot as ap
from hl_quant.autopilot.portfolios import spec as spec_mod
from hl_quant.autopilot.portfolios.spec import PortfolioConfigError, parse_portfolio, primary_policy
from hl_quant.autopilot.risk_budget import (
    DAY_MS,
    MAX_ACTIVE_SLEEVE_WEIGHT,
    QUARANTINE,
    RESERVE,
    SAFETY_CEILINGS,
    XS,
    check_paper_book,
    read_watch,
)
from hl_quant.common.io import write_json_atomic
from scripts.analytics import run_hl_autopilot_tick as ap_cli

REPO_CONFIG = Path(__file__).resolve().parents[1] / "config"
T0 = 20500 * DAY_MS + 3_600_000


def _primary_doc() -> dict[str, Any]:
    return yaml.safe_load((REPO_CONFIG / "portfolios" / "autopilot.yaml").read_text(encoding="utf-8"))


def _virtual_doc(**overrides: Any) -> dict[str, Any]:
    doc: dict[str, Any] = {
        "id": "test_pf",
        "runner": "virtual",
        "risk_profile": "neutral",
        "allocator": {"type": "evidence", "params": {"max_sleeve_weight": 0.20}},
    }
    doc.update(overrides)
    return doc


def _write_config(root: Path, doc: dict[str, Any]) -> Path:
    folder = root / "portfolios"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "autopilot.yaml").write_text(yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")
    return root


# --- ceilings ------------------------------------------------------------------------------------


def test_ceilings_are_read_only_and_the_repo_fund_sits_within_them() -> None:
    with pytest.raises(TypeError):
        SAFETY_CEILINGS["coin_cap"] = 1.0  # type: ignore[index]
    policy = primary_policy(REPO_CONFIG)
    assert policy.portable_alpha_overlay_cap == 0.0  # 0 is the tightest setting: no overlay
    for key, ceiling in SAFETY_CEILINGS.items():
        if key != "portable_alpha_overlay_cap":
            assert 0.0 < getattr(policy, key) <= ceiling, key


@pytest.mark.parametrize("key", sorted(SAFETY_CEILINGS))
def test_live_fund_file_above_a_ceiling_is_rejected(key: str) -> None:
    doc = _primary_doc()
    doc["limits"][key] = SAFETY_CEILINGS[key] * 1.5
    with pytest.raises(PortfolioConfigError, match=f"{key}=.* above its safety ceiling"):
        parse_portfolio(doc, "autopilot.yaml")


@pytest.mark.parametrize("key", sorted(SAFETY_CEILINGS))
def test_live_fund_file_at_a_ceiling_is_accepted(key: str) -> None:
    doc = _primary_doc()
    doc["limits"][key] = SAFETY_CEILINGS[key]
    assert getattr(parse_portfolio(doc, "autopilot.yaml").policy, key) == SAFETY_CEILINGS[key]


@pytest.mark.parametrize("key", sorted(SAFETY_CEILINGS))
def test_virtual_portfolio_above_a_ceiling_is_rejected(key: str) -> None:
    doc = _virtual_doc(limits={key: SAFETY_CEILINGS[key] + 0.001})
    with pytest.raises(PortfolioConfigError, match="above its safety ceiling"):
        parse_portfolio(doc, "test.yaml")


@pytest.mark.parametrize("profile", ["paper", "double_risk", "neutral"])
def test_named_risk_profiles_sit_within_the_ceilings(profile: str) -> None:
    parse_portfolio(_virtual_doc(risk_profile=profile), "test.yaml")


def test_negative_limit_and_zero_drawdown_scale_are_rejected() -> None:
    with pytest.raises(PortfolioConfigError, match=">= 0"):
        parse_portfolio(_virtual_doc(limits={"coin_cap": -0.01}), "test.yaml")
    with pytest.raises(PortfolioConfigError, match="sleeve_dd_scale"):
        parse_portfolio(_virtual_doc(limits={"sleeve_dd_scale": 0.0}), "test.yaml")


def test_live_fund_cannot_switch_off_the_net_delta_limit() -> None:
    doc = _primary_doc()
    doc["limits"]["net_delta_cap"] = 0.0
    with pytest.raises(PortfolioConfigError, match="net_delta_cap above 0"):
        parse_portfolio(doc, "autopilot.yaml")
    # A research portfolio may run without it (profiles paper and double_risk do).
    assert parse_portfolio(_virtual_doc(limits={"net_delta_cap": 0.0}), "test.yaml").policy.net_delta_cap == 0.0


@pytest.mark.parametrize(
    ("value", "key"),
    [("0.02", "coin_cap"), (True, "xs_cap"), (float("nan"), "cta_cap"), ("yes", "override_config_caps")],
)
def test_limit_values_of_the_wrong_type_are_rejected(value: Any, key: str) -> None:
    doc = _primary_doc()
    doc["limits"][key] = value
    with pytest.raises(PortfolioConfigError, match=f"limits.{key}"):
        parse_portfolio(doc, "autopilot.yaml")


# --- the live fund's file is complete -------------------------------------------------------------


def test_live_fund_file_must_list_every_limit() -> None:
    doc = _primary_doc()
    del doc["limits"]["coin_cap"]
    with pytest.raises(PortfolioConfigError, match="missing \\['coin_cap'\\]"):
        parse_portfolio(doc, "autopilot.yaml")


def test_live_fund_file_takes_no_risk_profile() -> None:
    doc = _primary_doc()
    doc["risk_profile"] = "double_risk"
    with pytest.raises(PortfolioConfigError, match="no risk_profile"):
        parse_portfolio(doc, "autopilot.yaml")


# --- sleeve weights --------------------------------------------------------------------------------


def _fixed_primary_doc() -> dict:
    doc = _primary_doc()
    doc.pop("selection", None)
    doc["allocator"] = {
        "type": "fixed",
        "name": "fixed_v3",
        "targets": {
            "hyperevm_yield_stack": 0.40,
            RESERVE: 0.05,
            "cex_dex_paper": 0.15,
            "micro_alpha_paper": 0.05,
            "promoted_alpha_pool_paper": 0.35,
        },
    }
    return doc


def test_fixed_target_above_the_sleeve_ceiling_is_rejected() -> None:
    doc = _fixed_primary_doc()
    targets = doc["allocator"]["targets"]
    targets["cex_dex_paper"] = MAX_ACTIVE_SLEEVE_WEIGHT + 0.05
    targets["hyperevm_yield_stack"] = 0.10  # stays within 100%
    with pytest.raises(PortfolioConfigError, match="cex_dex_paper is above the per-sleeve ceiling"):
        parse_portfolio(doc, "autopilot.yaml")


def test_passive_sleeves_are_not_held_to_the_active_sleeve_ceiling() -> None:
    doc = _fixed_primary_doc()
    targets = doc["allocator"]["targets"]
    targets["promoted_alpha_pool_paper"] = 0.0
    targets["hyperevm_yield_stack"], targets[RESERVE] = 0.45, 0.35
    assert parse_portfolio(doc, "autopilot.yaml").policy.target_map()[RESERVE] == 0.35


def test_quarantined_sleeve_cannot_take_weight() -> None:
    quarantined = sorted(QUARANTINE & spec_mod.SLEEVES)[0]
    doc = _fixed_primary_doc()
    doc["allocator"]["targets"][quarantined] = 0.01
    doc["allocator"]["targets"]["cex_dex_paper"] = 0.14
    with pytest.raises(PortfolioConfigError, match="quarantined"):
        parse_portfolio(doc, "autopilot.yaml")


@pytest.mark.parametrize("kind", ["evidence", "max_sharpe", "risk_parity"])
def test_allocator_sleeve_cap_above_the_ceiling_is_rejected(kind: str) -> None:
    doc = _virtual_doc(allocator={"type": kind, "params": {"max_sleeve_weight": MAX_ACTIVE_SLEEVE_WEIGHT + 0.05}})
    with pytest.raises(PortfolioConfigError, match="max_sleeve_weight .* above the per-sleeve ceiling"):
        parse_portfolio(doc, "test.yaml")


def test_core_weight_of_an_active_sleeve_above_the_ceiling_is_rejected() -> None:
    doc = _virtual_doc(
        allocator={"type": "max_sharpe", "params": {"core": {"cex_dex_paper": 0.45}, "active_budget": 0.40}}
    )
    with pytest.raises(PortfolioConfigError, match="per-sleeve ceiling"):
        parse_portfolio(doc, "test.yaml")


# --- one allocator switch is one line ------------------------------------------------------------


def test_portable_alpha_overlay_cap_above_ceiling_is_rejected() -> None:
    doc = _primary_doc()
    doc["limits"]["portable_alpha_overlay_cap"] = 0.30
    with pytest.raises(PortfolioConfigError, match="portable_alpha_overlay_cap"):
        parse_portfolio(doc, "autopilot.yaml")


def test_switching_the_live_allocator_is_a_file_edit(tmp_path: Path) -> None:
    doc = _primary_doc()
    doc["allocator"] = {
        "type": "max_sharpe",
        "params": {"core": {"hyperevm_yield_stack": 0.45}, "active_budget": 0.40, "max_sleeve_weight": 0.20},
    }
    doc["selection"] = {"allowed": ["cex_dex_paper", "micro_alpha_paper"]}
    policy = primary_policy(_write_config(tmp_path, doc))
    assert getattr(policy, "method", None) == "max_sharpe"
    assert policy.coin_cap == primary_policy(REPO_CONFIG).coin_cap


# --- the fund reads the file (fail closed) -------------------------------------------------------


def test_primary_policy_rejects_a_missing_or_broken_file(tmp_path: Path) -> None:
    with pytest.raises(PortfolioConfigError, match="autopilot.yaml"):
        primary_policy(tmp_path)
    doc = _primary_doc()
    doc["limits"]["coin_cap"] = 0.05
    with pytest.raises(PortfolioConfigError, match="coin_cap"):
        primary_policy(_write_config(tmp_path, doc))
    doc = _primary_doc()
    doc["runner"] = "virtual"
    with pytest.raises(PortfolioConfigError):
        primary_policy(_write_config(tmp_path / "v", doc))


def test_tick_script_uses_the_file_and_stops_before_the_tick_on_a_broken_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[Any] = []

    def fake_run(_client: Any, **kwargs: Any) -> dict[str, Any]:
        seen.append(kwargs["risk_policy"])
        return {"status": "duplicate_tick_skipped", "state": {"last_tick_ms": 1}}

    monkeypatch.setattr(ap, "run_autopilot_tick", fake_run)
    res = CliRunner().invoke(ap_cli.app, ["--data-root", str(tmp_path)])
    assert res.exit_code == 0, res.output
    assert seen == [primary_policy(REPO_CONFIG)]

    def broken(*_a: Any, **_kw: Any) -> Any:
        raise PortfolioConfigError("autopilot.yaml: coin_cap=0.05 is above its safety ceiling 0.02")

    monkeypatch.setattr(ap_cli, "primary_policy", broken)
    res = CliRunner().invoke(ap_cli.app, ["--data-root", str(tmp_path)])
    assert res.exit_code != 0
    assert isinstance(res.exception, PortfolioConfigError)
    assert len(seen) == 1  # the fund never ticked on the broken file


def _watch_book(root: Path) -> None:
    write_json_atomic(
        root / f"hl_{XS[0]}/state.json", {"equity_usd": 50000, "positions": {"BTC": {"qty": 100, "last_mark_px": 100}}}
    )
    write_json_atomic(
        root / "hl_autopilot" / "state.json",
        {
            "starting_capital_usd": 250000,
            "net_equity_usd": 250000,
            "gross_equity_usd": 250000,
            "last_tick_ms": T0,
            "last_rebalance_ms": T0,
            "last_sleeve_equities": {XS[0]: 50000},
            "sleeve_allocations_usd": {XS[0]: 25000, RESERVE: 225000},
        },
    )


def test_minute_risk_watch_reads_the_live_fund_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # BTC 100 -> 98 loses $100 on the funded basket: 0.04% NAV, under the file's 0.2% freeze limit.
    data = tmp_path / "data"
    _watch_book(data)
    check_paper_book(data, now_ms=T0 + 60_000, mids={"BTC": 98})
    assert read_watch(data / "hl_autopilot", T0, T0 + 60_001)["budget"]["mode"] == "normal"

    # The same book with a tighter freeze limit in the file freezes: the watch follows the file, not code.
    doc = deepcopy(_primary_doc())
    doc["limits"]["freeze_loss"] = 0.0003
    config = _write_config(tmp_path / "config", doc)
    monkeypatch.setattr(spec_mod, "default_config_root", lambda: config)
    other = tmp_path / "other"
    _watch_book(other)
    check_paper_book(other, now_ms=T0 + 60_000, mids={"BTC": 98})
    assert read_watch(other / "hl_autopilot", T0, T0 + 60_001)["budget"]["mode"] == "freeze"
