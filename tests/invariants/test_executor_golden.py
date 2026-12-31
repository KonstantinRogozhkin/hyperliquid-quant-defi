"""Golden snapshots of the Testnet executor: ``execute_rebalance_cycle``, its two-leg entry and
``reconcile_unhedged_leg_imbalance``, pinned before these functions were split into ``hl_quant.execution.testnet``.

Every scenario replays against an in-memory exchange (``executor_replay.py``) and pins the exact order and content
of the adapter calls, the pauses, the result, the audit log, the state files and the ``OrderLedger`` rows. A pure
refactoring must keep every snapshot. Numbers are compared within 1e-9 (libm differs in the last digit between
platforms), everything else exactly. A golden file holds its own input, so a change of the random generator does
not move it.

Regenerate only for an intentional behaviour change::

    EXECUTOR_GOLDEN_UPDATE=1 .venv/bin/pytest -q -n 0 tests/invariants/test_executor_golden.py
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any

import pytest

from hl_quant import hl_testnet_executor as ex
from tests.invariants.carry_golden import SECRET_VALUE_RE, first_mismatch
from tests.invariants.executor_replay import run_spec
from tests.invariants.executor_scenarios import RANDOM_SEEDS, SCENARIOS, all_scenarios

GOLDEN_DIR = Path(__file__).resolve().parents[1] / "fixtures" / "executor_golden"
UPDATE = os.environ.get("EXECUTOR_GOLDEN_UPDATE", "").strip() == "1"
NAMES = sorted([*SCENARIOS, *(f"random_{seed:05d}" for seed in RANDOM_SEEDS)])


def _dumps(doc: dict[str, Any]) -> str:
    """One line per adapter call / result field, so a drift shows up as a short diff."""

    def one(value: Any) -> str:
        return json.dumps(value, ensure_ascii=False)

    parts = []
    for key, value in doc.items():
        if isinstance(value, list) and value:
            body = "[\n  " + ",\n  ".join(one(v) for v in value) + "\n ]"
        elif isinstance(value, dict) and value and key != "spec":
            body = "{\n  " + ",\n  ".join(f"{one(k)}: {one(v)}" for k, v in value.items()) + "\n }"
        else:
            body = one(value)
        parts.append(f" {one(key)}: {body}")
    return "{\n" + ",\n".join(parts) + "\n}\n"


def _golden(name: str) -> dict[str, Any]:
    return json.loads((GOLDEN_DIR / f"{name}.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("name", NAMES)
def test_executor_golden(name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = GOLDEN_DIR / f"{name}.json"
    if UPDATE:
        spec = json.loads(json.dumps(all_scenarios()[name]))
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(_dumps({"spec": spec, **run_spec(spec, tmp_path / "root", monkeypatch)}), encoding="utf-8")
        return
    golden = _golden(name)
    mismatch = first_mismatch(golden, {"spec": golden["spec"], **run_spec(golden["spec"], tmp_path / "root", monkeypatch)})
    assert mismatch is None, f"{name}: the executor drifted from its golden snapshot at {mismatch}"


def test_golden_files_match_the_scenarios() -> None:
    assert sorted(p.stem for p in GOLDEN_DIR.glob("*.json")) == NAMES
    for name, (spec, fragments) in SCENARIOS.items():
        text = (GOLDEN_DIR / f"{name}.json").read_text(encoding="utf-8")
        golden = json.loads(text)
        assert golden["spec"] == json.loads(json.dumps(spec)), f"{name}: regenerate, its golden file has an older input"
        rendered = json.dumps({k: v for k, v in golden.items() if k != "spec"}, ensure_ascii=False)
        missing = [f for f in fragments if f not in rendered]
        assert not missing, f"{name} no longer shows what it is there to pin: {missing}"


def test_golden_files_hold_no_secrets_or_host_paths() -> None:
    for path in sorted(GOLDEN_DIR.glob("*.json")):
        text = path.read_text(encoding="utf-8")
        assert not SECRET_VALUE_RE.search(text), f"{path.name}: secret-like value"
        assert not any(host in text for host in ("pytest-of-", "/Users/", "/home/", "/private/")), f"{path.name}: host path"


# --------------------------------------------------------------------------- unparsable numbers are skipped, not fatal

NOW = 1_796_000_000_000


def test_pair_helpers_skip_unparsable_numbers() -> None:
    assert ex.canonical_pair_id({"BTC": "x", "ETH": 1.0, "SOL": -1.0, "HYPE": None}) == "ETH/SOL"  # type: ignore[dict-item]
    state = ex.PairExecutionState(pair_id="p", legs={"BTC": 1.0, "ETH": -1.0, "SOL": None}, target_notional_usd=100.0)  # type: ignore[arg-type]
    assert state.legs == ("BTC", "ETH", "SOL")
    assert state.target_notional_by_leg == {"BTC": 100.0, "ETH": -100.0}
    ctrl = ex.PairExecutionController.from_pair_groups([{"BTC": 0.1, "ETH": -0.1}], equity_usd=1_000.0, opened_ms=NOW)
    held: dict[str, Any] = {"BTC": "x", "ETH": -100.0, "SOL": None, "": 5.0, "HYPE": math.nan}
    assert ctrl._allocate_positions_to_pairs(held) == {"BTC/ETH": {"BTC": 0.0, "ETH": -100.0}}
    audit = ex.audit_paired_universe_parity(held, [{"BTC": 0.1, "ETH": -0.1}])
    assert audit["active_live_coins"] == ["ETH"] and audit["unpaired_coins"] == ["ETH"]


def test_planner_skips_unparsable_quotes() -> None:
    meta = {c: ex.AssetSpec(c, sz_decimals=3, max_leverage=10) for c in ("BTC", "ETH", "SOL")}
    bbo: dict[str, Any] = {"BTC": ("x", 100.0, NOW), "ETH": (99.0, [], NOW), "SOL": (99.9, 100.1, NOW)}
    account = ex.AccountSnapshot(1_000.0, 1_000.0, {}, [], NOW)
    orders = ex.plan_rebalance_orders(account, {"BTC": 0.1, "ETH": 0.1, "SOL": 0.1}, meta, bbo, ex.RiskLimits(), now_ms=NOW)
    assert [o.coin for o in orders] == ["SOL"]


def test_book_readers_skip_unparsable_levels() -> None:
    good = {"px": "10", "sz": "2", "n": 2}
    assert ex._top_n_depth_usd([{"px": "x", "sz": "1"}, {"px": "1", "sz": []}, good, "level"]) == 20.0
    levels = [[good, {"px": "x", "sz": "1", "n": 1}, {"px": "9", "sz": "bad", "n": 1}], [{"px": "11", "sz": "1", "n": 1}]]
    own = [
        {"coin": "BTC", "side": "B", "limitPx": "x", "sz": "1"},
        {"coin": "BTC", "side": "B", "limitPx": "10", "sz": None},
        {"coin": "BTC", "side": "B", "limitPx": "10", "sz": "0.5"},
    ]
    assert ex.strip_own_orders_from_l2_levels(levels, own, "BTC") == [[{"px": "10", "sz": "1.5", "n": 1}], levels[1]]


def test_cooldown_file_skips_unparsable_entries(tmp_path: Path) -> None:
    path = tmp_path / "cooldowns.json"
    path.write_text(json.dumps({"BTC": NOW + 1, "ETH": "x", "SOL": None, "HYPE": NOW, "": NOW + 5, "DOGE": str(NOW + 7)}), encoding="utf-8")
    assert ex._load_coin_sl_cooldowns(path, NOW) == {"BTC": NOW + 1, "DOGE": NOW + 7}
    for text in ("[1]", "{broken"):
        path.write_text(text, encoding="utf-8")
        assert ex._load_coin_sl_cooldowns(path, NOW) == {}
