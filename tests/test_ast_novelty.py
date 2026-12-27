"""Structural distance between strategy sources: what counts as the same template."""

from __future__ import annotations

import pytest

from hl_quant.common import ast_novelty as an

TEMPLATE = '''
import numpy as np
STRATEGY_MODE = "hl_single_venue"

def _project(signal, view):
    weights = signal.sub(signal.mean(axis=1), axis=0)
    weights = weights.div(weights.abs().sum(axis=1).clip(lower=1e-9), axis=0)
    return weights.clip(-0.2, 0.2).fillna(0.0)

def generate_weights(view, config):
    """Pair volume expansion."""
    legs = list(config.get("legs", ["ZEC", "SOL"]))
    window = int(config.get("window", 72))
    close = view.hl_close.astype(float)
    volume = view.hl_notional.astype(float)
    ret = close.pct_change()
    burst = volume.rolling(window).mean() / volume.rolling(336).mean() - 1.0
    signal = (ret.rolling(window).sum() * burst.clip(0.0, 3.0))[legs]
    return _project(signal, view)
'''
OTHER_SIGNAL = TEMPLATE.replace(
    "burst = volume.rolling(window).mean() / volume.rolling(336).mean() - 1.0",
    "carry = view.hl_rate_h.ewm(span=window).mean() - view.hl_premium.rolling(24).median()",
).replace("signal = (ret.rolling(window).sum() * burst.clip(0.0, 3.0))[legs]", "signal = -carry.rank(axis=1)[legs]")


def _distance(a: str, b: str) -> float:
    d = an.ast_distance(a, b)
    assert d is not None and d == an.ast_distance(b, a)
    return d


@pytest.mark.parametrize(
    "same",
    [
        TEMPLATE.replace("72", "96").replace("336", "504"),
        TEMPLATE.replace("burst", "vol_ratio").replace("close", "px").replace("hl_px", "hl_close"),
        TEMPLATE.replace('"""Pair volume expansion."""', '"""Another story."""  # and a comment'),
        TEMPLATE.replace("(view, config):", "(view, config: dict) -> object:"),
        TEMPLATE.replace("ret.rolling(window).sum() * burst.clip(0.0, 3.0)", "burst.clip(0.0, 3.0) * ret.rolling(window).sum()"),
    ],
    ids=["windows", "names", "docs", "annotations", "operand-order"],
)
def test_cosmetic_changes_are_the_same_structure(same: str) -> None:
    assert same != TEMPLATE
    assert _distance(TEMPLATE, same) == pytest.approx(0.0)


def test_another_basket_is_the_same_template_but_not_identical() -> None:
    pair = TEMPLATE.replace('["ZEC", "SOL"]', '["WLD", "TAO"]')
    basket = TEMPLATE.replace('["ZEC", "SOL"]', '["WLD", "TAO", "FET", "ENA"]')
    assert 0.0 < _distance(TEMPLATE, pair) < an.TEMPLATE_DISTANCE
    assert 0.0 < _distance(TEMPLATE, basket) < an.TEMPLATE_DISTANCE


def test_coin_names_do_not_change_what_follows() -> None:
    source = (
        "def generate_weights(view, config):\n    px = view.hl_close\n    mid = px['AAVE'] + px['ZEC']\n"
        "    ratio = px.apply(lambda col: col / mid)\n"
        + "".join(f"    x{i} = ratio.rolling({i + 2}).mean().rank(axis=1)\n" for i in range(30))
        + "    return x0\n"
    )
    swaps = [source.replace("AAVE", coin) for coin in ("SOL", "BTC", "WLD", "TAO", "XRP", "DOGE")]
    assert max(_distance(source, s) for s in swaps) < 0.05  # whichever way the two operands happen to sort
    assert _distance(source, source.replace("lambda col: col", "lambda c: c")) == pytest.approx(0.0)


def test_an_extra_line_does_not_make_a_new_template() -> None:
    padded = TEMPLATE.replace("    legs =", "    n_rows = len(view.hours)\n    legs =")
    assert 0.0 < _distance(TEMPLATE, padded) < an.TEMPLATE_DISTANCE


def test_shared_portfolio_code_does_not_hide_a_new_signal() -> None:
    assert _distance(TEMPLATE, OTHER_SIGNAL) > an.TEMPLATE_DISTANCE
    # The same holds for a long shared helper, and a signal moved into a helper still shows.
    padding = "    weights = weights.where(weights.abs() > 0.01, 0.0)\n" * 40
    long_a, long_b = (s.replace("    return weights.clip", padding + "    return weights.clip") for s in (TEMPLATE, OTHER_SIGNAL))
    assert _distance(long_a, long_b) > an.TEMPLATE_DISTANCE
    assert _distance(TEMPLATE, TEMPLATE.replace("weights.clip(-0.2, 0.2)", "weights.rank(axis=1)")) > 0.0


@pytest.mark.parametrize("order", [("_signal", "_feature"), ("_feature", "_signal")])
def test_a_helper_counts_wherever_it_is_defined(order: tuple[str, str]) -> None:
    helpers = {
        "_signal": "def _signal(view):\n    return _feature(view).rolling(WINDOW).mean()\n",
        "_feature": "def _feature(view):\n    return view.hl_close.pct_change()\n",
    }
    entry = "def generate_weights(view, config):\n    return _signal(view)\n"
    source = entry + "".join(helpers[name] for name in order) + "WINDOW = 24\n"
    assert _distance(source, source.replace("view.hl_close.pct_change()", "-view.hl_rate_h.ewm(span=24).mean()")) > 0.0
    assert _distance(source, "".join(helpers.values()) + "WINDOW = 72\n" + entry) == pytest.approx(0.0)


def test_recursive_helpers_are_measured() -> None:
    source = (
        "def _a(x, n):\n    return _b(x, n - 1) if n else x\n"
        "def _b(x, n):\n    return _a(x.shift(1), n)\n"
        "def generate_weights(view, config):\n    return _a(view.hl_close, 3)\n"
    )
    assert _distance(source, source) == 0.0
    assert _distance(source, source.replace("x.shift(1)", "x.diff()")) > 0.0


def test_reading_another_field_shows_downstream() -> None:
    assert _distance(TEMPLATE, TEMPLATE.replace("view.hl_notional", "view.hl_trades")) > 0.1


def test_unreadable_sources_are_not_measured() -> None:
    for source in ("", "def broken(:", "x = 1\n", "\x00"):
        assert an.ast_distance(TEMPLATE, source) is None
        assert an.ast_complexity(source) is None


def test_complexity_counts_operations_and_numbers() -> None:
    source = "def generate_weights(view, config):\n    return view.hl_close.rolling(72).mean() - 1.5\n"
    assert an.ast_complexity(source) == 5  # two calls, one operator, two numbers
    assert (an.ast_complexity(TEMPLATE) or 0) > 5


def test_families_are_founded_by_the_first_member() -> None:
    sources = {
        "first": TEMPLATE,
        "other_window": TEMPLATE.replace("72", "24"),
        "other_signal": OTHER_SIGNAL,
        "other_coins": TEMPLATE.replace("ZEC", "WLD"),
        "broken": "def broken(:",
    }
    families = an.cluster_families(sources)
    assert families == {
        "first": an.family_id(TEMPLATE),
        "other_window": an.family_id(TEMPLATE),
        "other_coins": an.family_id(TEMPLATE),
        "other_signal": an.family_id(OTHER_SIGNAL),
    }
