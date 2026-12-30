"""``config_hash`` is stored in states, trades and epochs on disk: the same config must hash the same in every release."""

from __future__ import annotations

import pytest

from hl_quant.common.build_info import _DYNAMIC_RATE_CONFIG_KEYS, compute_config_hash


@pytest.mark.parametrize(
    ("config", "expected"),
    [
        (None, "default"),
        ("x", "ba2df4903a2c"),
        ({"b": 2, "a": 1.5, "n": None}, "cf519599f1e3"),
        ({"n": None, "a": 1.5, "b": 2}, "cf519599f1e3"),  # key order does not matter
    ],
)
def test_config_hash_is_pinned(config: object, expected: str) -> None:
    assert compute_config_hash(config) == expected


def test_live_market_rates_do_not_change_the_hash() -> None:
    assert _DYNAMIC_RATE_CONFIG_KEYS == {
        "idle_cash_lending_apr_pct",
        "reserve_benchmark_apr_pct",
        "reserve_tier0_apr_pct",
        "live_tier0_apr_pct",
        "default_tier0_lending_apr_pct",
        "default_hlp_apr_pct",
        "usdt_usdc_fx_rate",
        "live_borrow_apr_pct",
    }
    config = {"b": 2, "a": 1.5, "n": None}
    for key in _DYNAMIC_RATE_CONFIG_KEYS:
        assert compute_config_hash({**config, key: 9.9}) == "cf519599f1e3", key
    assert compute_config_hash({**config, "max_slots": 9.9}) != "cf519599f1e3"
