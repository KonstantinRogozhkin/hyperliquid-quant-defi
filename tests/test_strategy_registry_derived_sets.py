"""Strategy sets derived from the registry equal the hand-written literals they replaced.

The golden values were copied from the code before the change (origin/main 4356412b). Several of the sets
decide where the fund's money goes, so their members and, where a list is iterated, their order are pinned for
the strategies of ``registry_golden.RECORDED_STRATEGY_IDS``.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from hl_quant import hl_activity_log, hl_capital_efficiency, hl_counterfactual, hl_strategy_updates
from hl_quant.api import app as api_app
from hl_quant.api.overview_payload import PAPER_BOOK_FILES
from hl_quant.autopilot import sleeve_metrics
from hl_quant.autopilot.caps import _CARRY_SLEEVES
from hl_quant.autopilot.config import _XSEC_ALPHA_SLEEVES
from hl_quant.autopilot.weights import compute_autopilot_target_weights
from hl_quant.diagnostics import standards
from hl_quant.diagnostics.telemetry import _shared
from hl_quant.domain import strategy_registry as sr
from hl_quant.domain.strategy_registry import STRATEGY_REGISTRY, StrategyRegistry, StrategySpec
from hl_quant.portfolio import projection
from tests.invariants.registry_golden import recorded

_XS = (
    "xsec_alpha_paper",
    "xs_funding_shock_paper",
    "xs_session_vol_paper",
    "xs_clv_pressure_paper",
    "xs_funding_vr_paper",
)
_SANDBOX = (
    "options_vrp_paper",
    "hip3_tradfi_mm_paper",
    "hip3_equity_rv_paper",
    "cex_dex_basis_paper",
    "crowding_fade_paper",
    "hlp_flow_liq_paper",
)
_MARKET_NEUTRAL = (
    "spot_perp_paper",
    "cross_dex_paper",
    "cex_dex_paper",
    "stat_arb_paper",
    "hip3_paper",
    "boros_paper",
    "micro_alpha_paper",
    *_XS,
    "promoted_alpha_pool_paper",
)

# --------------------------------------------------------------------------- fund allocator


def test_allocator_weight_sets_match_the_former_literals() -> None:
    # Without a single eligible sleeve every candidate gets an explicit zero, in the order of the candidates.
    empty = recorded(compute_autopilot_target_weights({}, cta_active=False))
    assert list(empty)[:15] == [*_MARKET_NEUTRAL, "mm_as_sleeve", "metamodel_paper"]
    assert set(list(empty)[15:]) <= {"tier0_lending_reserve", "hlp_savings_reserve", "crisis_cta", "hyperevm_yield_stack"}
    assert recorded(_CARRY_SLEEVES) == {
        "spot_perp_paper",
        "cross_dex_paper",
        "cex_dex_paper",
        "hip3_paper",
        "boros_paper",
    }
    assert recorded(_XSEC_ALPHA_SLEEVES) == {*_XS, "promoted_alpha_pool_paper"}
    assert set(recorded(sr.carry_sleeve_ids())) == {"spot_perp_paper", "cross_dex_paper", "cex_dex_paper", "hip3_paper"}


@pytest.mark.parametrize("has_queue", [False, True])
def test_sleeve_ticks_paths_match_the_former_literal(tmp_path: Path, has_queue: bool) -> None:
    mm_dir = "hl_mm_testnet"
    if has_queue:
        mm_dir = "hl_mm_paper_queue"
        (tmp_path / mm_dir).mkdir()
        (tmp_path / mm_dir / "summary.json").write_text("{}", encoding="utf-8")
    golden = [(name, f"hl_{name}") for name in _MARKET_NEUTRAL]
    golden += [("metamodel_paper", "hl_metamodel"), ("mm_as_sleeve", mm_dir)]
    golden += [(name, f"hl_{name}") for name in _SANDBOX]
    assert list(recorded(sleeve_metrics.sleeve_ticks_paths(tmp_path)).items()) == [
        (name, tmp_path / folder / "ticks.parquet") for name, folder in golden
    ]


def test_margin_pools_match_the_former_literals() -> None:
    assert recorded(hl_capital_efficiency.HYPERCORE_MARGIN_SLEEVES) == {
        "stat_arb_paper",
        *_XS,
        "promoted_alpha_pool_paper",
        "micro_alpha_paper",
        "crisis_cta",
        "options_vrp_paper",
        "hip3_equity_rv_paper",
        "hip3_tradfi_mm_paper",
        "crowding_fade_paper",
        "hlp_flow_liq_paper",
    }
    assert recorded(hl_capital_efficiency.CEX_MARGIN_SLEEVES) == {"cex_dex_paper", "cex_dex_basis_paper"}


def test_risk_clusters_match_the_former_literal() -> None:
    golden = dict.fromkeys((*_XS, "promoted_alpha_pool_paper"), "xs_momentum_cluster")
    golden |= dict.fromkeys(
        ("spot_perp_paper", "cross_dex_paper", "cex_dex_paper", "hip3_paper", "boros_paper"), "carry_cluster"
    )
    golden |= {"stat_arb_paper": "stat_arb_cluster", "crisis_cta": "cta_cluster"}
    golden |= dict.fromkeys(("micro_alpha_paper", "listing_short_paper"), "event_micro_cluster")
    golden |= dict.fromkeys(("mm_paper_queue", "mm_as_sleeve"), "mm_cluster")
    golden |= dict.fromkeys(
        (
            "tier0_reserve",
            "tier0_lending_reserve",
            "hlp_vault",
            "hlp_savings_reserve",
            "yield_stack",
            "hyperevm_yield_stack",
        ),
        "reserve_cluster",
    )
    assert recorded(projection.SLEEVE_RISK_CLUSTERS) == golden


def test_readiness_allocator_names_match_the_former_literal() -> None:
    golden = {name: name for name in _MARKET_NEUTRAL if name not in ("spot_perp_paper", "cross_dex_paper")}
    golden |= {"spot_perp": "spot_perp_paper", "cross_dex": "cross_dex_paper"}
    golden |= {"mm_paper_queue": "mm_as_sleeve", "mm_as": "mm_as_sleeve", "metamodel": "metamodel_paper"}
    golden |= {"listing_short_paper": "listing_short_paper"}
    assert recorded(sr.analytics_allocator_sleeves()) == golden


# --------------------------------------------------------------------------- names

_SLEEVE_ALIASES = {
    "spot_perp": "spot_perp_paper",
    "spot_perp_hlp": "spot_perp_paper",
    "cross_dex": "cross_dex_paper",
    "cex_dex": "cex_dex_paper",
    "hip3": "hip3_paper",
    "stat_arb": "stat_arb_paper",
    "boros": "boros_paper",
    "micro_alpha": "micro_alpha_paper",
    "xsec_alpha": "xsec_alpha_paper",
    "xs_funding_shock": "xs_funding_shock_paper",
    "xs_session_vol": "xs_session_vol_paper",
    "xs_clv_pressure": "xs_clv_pressure_paper",
    "xs_funding_vr": "xs_funding_vr_paper",
    "listing_short": "listing_short_paper",
    "promoted_alpha_pool": "promoted_alpha_pool_paper",
}
# Aliases the short tables did not list; both callers resolved them through the canonical map or the route map.
_LATER_ALIASES = {
    "hip3_carry": "hip3_paper",
    "boros_yu": "boros_paper",
    "stat_arb_exit_monitor": "stat_arb_paper",
}
_SLEEVE_IDS = {sid: sid for sid in (*_MARKET_NEUTRAL, "listing_short_paper")}


def test_canonical_strategy_map_matches_the_former_literal() -> None:
    assert recorded(standards.CANONICAL_STRATEGY_MAP) == {
        # The former literal did not list them: the activity log showed their jobs without a strategy.
        **{sid: sid for sid in _SANDBOX},
        **_SLEEVE_ALIASES,
        **_LATER_ALIASES,
        **_SLEEVE_IDS,
        "xs_meta_combiner": "xs_meta_combiner",
        "mm_as": "mm_as",
        "mm_as_sleeve": "mm_as",
        "mm_paper_queue": "mm_as",
        "mm_testnet": "mm_as",
        "testnet_alo": "testnet_alo",
        "testnet_alo_live": "testnet_alo",
        "testnet_executor": "testnet_alo",
        "metamodel": "metamodel",
        "metamodel_paper": "metamodel",
        "crisis_cta": "crisis_cta",
        "autopilot": "autopilot",
        "autopilot_allocator": "autopilot",
        "tier0_lending_reserve": "tier0_lending_reserve",
        "hlp_savings_reserve": "hlp_savings_reserve",
        "hyperevm_yield_stack": "hyperevm_yield_stack",
        "nmr_hedge_paper": "nmr_hedge_paper",
        "nmr_hedge": "nmr_hedge_paper",
    }


def test_telemetry_names_resolve_as_before() -> None:
    assert recorded(_shared._STRATEGY_ALIASES) == {**_SLEEVE_ALIASES, **_SLEEVE_IDS, **_LATER_ALIASES}
    # Every caller falls back to the canonical id, so the later aliases change no answer.
    assert all(standards.canonical_strategy_id(name) == sid for name, sid in _shared._STRATEGY_ALIASES.items())


def test_updates_names_resolve_as_before() -> None:
    assert recorded(hl_strategy_updates.UPDATES_CANONICAL_STRATEGY_ALIASES) == {
        **_SLEEVE_ALIASES,
        **_LATER_ALIASES,
        "metamodel_paper": "metamodel",
        "mm_as": "mm_paper_queue",
        "mm_as_sleeve": "mm_paper_queue",
        "mm_testnet": "mm_paper_queue",
        "testnet_alo": "testnet_alo_live",
        "testnet_executor": "testnet_alo_live",
        "autopilot_allocator": "autopilot",
        "nmr_hedge": "nmr_hedge_paper",
    }
    # The route turns the later aliases into an analytics id before it asks for the feed.
    for name, sid in {**_LATER_ALIASES, "mm_testnet": "mm_paper_queue"}.items():
        assert api_app._resolve_strategy_route_id(name, hl_strategy_updates.STRATEGY_ID_ALIASES) == sid


def test_activity_log_names_the_same_jobs() -> None:
    assert hl_activity_log._job_strategy("autopilot_allocator") == "autopilot"
    assert hl_activity_log._job_strategy(" XS_Funding_VR ") == "xs_funding_vr_paper"
    assert hl_activity_log._job_strategy("xs_meta_combiner") == "xs_meta_combiner"
    assert [hl_activity_log._job_strategy(name) for name in _SANDBOX] == list(_SANDBOX)
    assert hl_activity_log._job_strategy("data_backup") is None


def test_activity_log_reads_the_same_trade_ledgers() -> None:
    golden = {name: f"hl_{name}/trades.parquet" for name in (*_MARKET_NEUTRAL, "listing_short_paper")}
    golden["spot_perp"] = golden.pop("spot_perp_paper")
    golden["cross_dex"] = golden.pop("cross_dex_paper")
    assert recorded(dict(hl_activity_log.TRADE_LEDGERS)) == golden
    assert len(dict(hl_activity_log.TRADE_LEDGERS)) == len(hl_activity_log.TRADE_LEDGERS)


def test_summary_metrics_rows_match_the_former_literal() -> None:
    golden = [
        ("boros_paper", "Rates"),
        ("micro_alpha_paper", "MicroAlpha"),
        *((name, "Market Neutral") for name in _XS),
        ("listing_short_paper", "Event Driven"),
        ("promoted_alpha_pool_paper", "Market Neutral"),
    ]
    rows = sr.summary_metrics_rows()
    assert list(recorded(rows).items()) == golden  # the order of the rows in /metrics
    # The collector looks the summary up in the overview, which lists the books by artifact key.
    assert set(rows) <= set(PAPER_BOOK_FILES)


# --------------------------------------------------------------------------- diagnostics


def test_diagnostics_sets_match_the_former_literals() -> None:
    assert recorded(hl_counterfactual._BIDIRECTIONAL_STRATEGIES) == {
        "cex_dex_paper",
        "cross_dex_paper",
        "hip3_paper",
        "boros_paper",
    }
    # Sleeves whose look-through APR comes from their own equity track.
    assert set(recorded(sr.event_alpha_sleeve_ids())) == {"stat_arb_paper", "micro_alpha_paper", *_XS, "promoted_alpha_pool_paper"}


# --------------------------------------------------------------------------- a new book


def test_new_book_reaches_every_view() -> None:
    extra = StrategySpec(
        id="new_xs_paper",
        engine="xsec",
        display_name="New XS",
        analytics_id="new_xs",
        aliases=("new_xs_alias",),
        artifact_dir="hl_new_xs_paper",
        artifact_key="new_xs_paper",
        telemetry_sleeve=True,
        margin_pool="hypercore",
    )
    reg = StrategyRegistry([*STRATEGY_REGISTRY, extra])
    assert list(sr.paper_book_artifacts(reg).items())[-1] == ("new_xs_paper", "hl_new_xs_paper/state.json")
    assert sr.trade_ledgers(reg)["new_xs"] == "hl_new_xs_paper/trades.parquet"
    assert sr.summary_metrics_rows(reg)["new_xs"] == "Market Neutral"
    assert sr.canonical_strategy_names(reg)["new_xs_alias"] == "new_xs_paper"
    assert sr.telemetry_strategy_names(reg)["new_xs_alias"] == "new_xs_paper"
    assert sr.updates_strategy_names(reg)["new_xs_alias"] == "new_xs_paper"
    assert sr.analytics_allocator_sleeves(reg)["new_xs"] == "new_xs_paper"
    assert list(sr.allocator_tick_dirs(reg).items())[-1] == ("new_xs_paper", "hl_new_xs_paper")
    assert "new_xs_paper" in sr.margin_pool_sleeves("hypercore", reg)


def test_registry_rejects_bad_allocator_name_and_margin_pool() -> None:
    with pytest.raises(ValueError, match="is not an alias"):
        StrategyRegistry([StrategySpec(id="a", engine="cta", allocator_name="b")])
    with pytest.raises(ValueError, match="invalid margin pool"):
        StrategyRegistry([StrategySpec(id="a", engine="cta", margin_pool="bank")])  # type: ignore[arg-type]
