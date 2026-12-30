"""The allocator must give the same numbers in every process.

Python orders a set of names by ``PYTHONHASHSEED``, new in every process, and a float sum depends on the order of its
terms. The worker starts a process per tick, so the last digit of a sum over a set of sleeves changed from tick to
tick, and half of the L1 distance between two books of 4-digit weights, which often ends in an exact half of the
last printed digit, moved by 0.01% of NAV.

``sum()`` of Python 3.12 compensates the rounding and hides most of it. Production and CI run 3.11, which does not.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

import hl_quant

PROBE = Path(__file__).with_name("hash_seed_probe.py")
SEEDS = ("0", "1", "2", "3")


def test_allocator_numbers_do_not_depend_on_the_hash_seed() -> None:
    # CI runs from the checkout, the package is not installed there.
    env = {**os.environ, "PYTHONPATH": str(Path(hl_quant.__file__).resolve().parents[1])}
    runs = [
        subprocess.Popen(
            [sys.executable, str(PROBE)],
            env={**env, "PYTHONHASHSEED": seed},
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        for seed in SEEDS
    ]
    results = []
    for run in runs:
        stdout, stderr = run.communicate(timeout=300)
        assert run.returncode == 0, stderr[-2000:]
        results.append(json.loads(stdout))

    differ = [name for name in results[0] if any(other[name] != results[0][name] for other in results[1:])]
    assert not differ, f"results that change with PYTHONHASHSEED: {differ}; iterate the set of names in sorted order"
