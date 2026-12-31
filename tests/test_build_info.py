"""``config_hash`` is stored in states, trades and epochs on disk: the same config must hash the same in every release."""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys

import pytest

from hl_quant.common import build_info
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


_HASH_OF_SETS = """
from hl_quant.alpha.markout import MarkoutConfig
from hl_quant.common.build_info import compute_config_hash
print(compute_config_hash(MarkoutConfig()), compute_config_hash({"skip": {"BTC", "ETH", "SOL"}, "nested": [frozenset("abcd")]}))
"""


def test_a_config_with_a_set_hashes_the_same_in_every_process() -> None:
    """A set prints in an order that changes with ``PYTHONHASHSEED``, so each process stamped its own hash."""
    src = str(Path(build_info.__file__).resolve().parents[2])  # CI runs from the checkout, the package is not installed there
    seen = set()
    for seed in ("0", "1", "2", "3"):
        env = {**os.environ, "PYTHONHASHSEED": seed, "PYTHONPATH": src}
        run = subprocess.run([sys.executable, "-c", _HASH_OF_SETS], env=env, capture_output=True, text=True, check=True)
        seen.add(run.stdout.strip())
    assert seen == {"b523e4a7fae4 4ff93268bb91"}


def test_a_set_that_printed_the_same_everywhere_keeps_its_hash() -> None:
    assert compute_config_hash({"s": frozenset()}) == compute_config_hash({"s": "frozenset()"})
    assert compute_config_hash({"s": {"BTC"}}) == compute_config_hash({"s": "{'BTC'}"})
    assert compute_config_hash({"s": {"BTC"}}) != compute_config_hash({"s": {"ETH"}})
