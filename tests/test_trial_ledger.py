"""The trial journal: every check counts once, for good, and against every other check."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import math
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from hl_quant.common import ast_novelty as an
from hl_quant.common import trial_ledger as tl
from hl_quant.strategy_sandbox import ForwardProvenance

ROOT = Path(__file__).resolve().parents[1]
CLI = ROOT / "scripts" / "analytics" / "trial_ledger.py"
STRATEGY = '''
def generate_weights(view, config):
    coin = str(config.get("coin", "ZEC"))
    close = view.hl_close.astype(float)
    volume = view.hl_notional.astype(float)
    burst = volume.rolling(72).mean() / volume.rolling(336).mean()
    signal = close.pct_change().rolling(72).sum() * burst.clip(0.0, 3.0)
    return signal.sub(signal.mean(axis=1), axis=0).where(signal.columns == coin, 0.0)
'''


def _returns(sharpe_ann: float, seed: int = 0, start: str = "2025-01-01") -> pd.Series:
    z = np.random.default_rng(seed).normal(size=365)
    values = 0.01 * ((z - z.mean()) / z.std(ddof=1) + sharpe_ann / math.sqrt(365.0))
    return pd.Series(values, index=pd.date_range(start, periods=365, tz="UTC"))


def _record(path: Path, **overrides: object) -> tuple[dict, bool]:
    fields: dict = {
        "session_id": "s1",
        "return_class": "C",
        "mechanism": "pair volume expansion",
        "variant": "ZEC 72h",
        "venue_scope": "hl_live_pool_8feat",
        "verdict": "drop",
        "daily_net_returns": _returns(1.0),
    }
    return tl.record_trial(path, **{**fields, **overrides})


def test_record_is_appended_and_the_same_check_counts_once(tmp_path: Path) -> None:
    path = tmp_path / "trials.jsonl"
    now = datetime(2026, 12, 26, 12, 0, tzinfo=timezone.utc)
    first, added = _record(path, source=STRATEGY, config={"coin": "ZEC"}, now=now)
    assert added and first["ts_utc"] == "2026-12-26T12:00:00Z"
    assert first["n_days"] == 365 and first["net_sharpe_ann"] == pytest.approx(1.0)
    assert (first["first_day"], first["last_day"]) == ("2025-01-01", "2025-12-31")
    before = path.read_bytes()

    again, added = _record(path, source=STRATEGY, config={"coin": "ZEC"}, session_id="s2", verdict="keep")
    assert not added and again == first and path.read_bytes() == before

    # Another config, another data period and another label are other looks at the data.
    assert _record(path, source=STRATEGY, config={"coin": "SOL"})[1]
    assert _record(path, source=STRATEGY, config={"coin": "ZEC"}, daily_net_returns=_returns(1.0, seed=1))[1]
    assert _record(path, source=STRATEGY, config={"coin": "ZEC"}, variant="ZEC 96h")[1]
    assert path.read_bytes().startswith(before)
    records, unreadable = tl.read_trials(path)
    assert len(records) == 4 and unreadable == 0


def test_the_same_returns_over_other_days_are_another_trial(tmp_path: Path) -> None:
    path = tmp_path / "trials.jsonl"
    idle = _returns(0.0) * 0.0  # an inactive strategy returns the same zeros in every period
    assert _record(path, daily_net_returns=idle)[1]
    assert not _record(path, daily_net_returns=idle)[1]
    assert _record(path, daily_net_returns=idle.shift(90, freq="D"))[1]
    assert tl.summarize(tl.read_trials(path)[0])["n_trials"] == 2


def test_returns_need_one_value_per_day(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="indexed by day"):
        _record(tmp_path / "trials.jsonl", daily_net_returns=_returns(1.0).reset_index(drop=True))
    with pytest.raises(ValueError, match="one value per day"):
        _record(tmp_path / "trials.jsonl", daily_net_returns=pd.concat([_returns(1.0), _returns(1.0)]))


def test_one_template_on_many_coins_is_one_family_and_many_trials(tmp_path: Path) -> None:
    path = tmp_path / "trials.jsonl"
    for i, coin in enumerate(("ZEC", "SOL", "WLD", "TAO")):
        _record(path, source=STRATEGY.replace("ZEC", coin), variant=coin, daily_net_returns=_returns(0.5, seed=i))
    other = STRATEGY.replace("close.pct_change().rolling(72).sum() * burst.clip(0.0, 3.0)", "-view.hl_rate_h.ewm(span=24).mean()")
    record, _ = _record(path, source=other, variant="carry", mechanism="funding carry")
    assert record["nearest_ast_distance"] > an.TEMPLATE_DISTANCE

    result = tl.summarize(tl.read_trials(path)[0])
    assert result["n_trials"] == 5
    assert [(f["template_family_id"], f["trials"]) for f in result["by_family"]] == [
        (an.family_id(STRATEGY), 4),
        (an.family_id(other), 1),
    ]


def test_a_copy_of_a_promoted_model_is_recognised(tmp_path: Path) -> None:
    record, _ = _record(
        tmp_path / "trials.jsonl", source=STRATEGY.replace("72", "48"), known_sources={"hl_promoted": STRATEGY}
    )
    assert record["nearest_ast_ref"] == "hl_promoted" and record["nearest_ast_distance"] == 0.0
    assert record["template_family_id"] == an.family_id(STRATEGY)


def test_trials_without_code_group_by_mechanism(tmp_path: Path) -> None:
    path = tmp_path / "trials.jsonl"
    a, _ = _record(path, variant="VIX 1d", mechanism="VIX throttle", return_class="D", venue_scope="v5_overlay")
    b, _ = _record(path, variant="VIX 5d", mechanism="vix throttle ", return_class="D", venue_scope="v5_overlay")
    assert a["template_family_id"] == b["template_family_id"] and a["code_sha256"] is None


def test_every_trial_makes_the_others_less_significant(tmp_path: Path) -> None:
    path = tmp_path / "trials.jsonl"
    _record(path, variant="winner", daily_net_returns=_returns(3.0))
    alone = tl.summarize(tl.read_trials(path)[0])
    assert alone["significant"] == 1
    for i in range(60):  # dropped before they had a return series: they still count
        _record(path, variant=f"rejected {i}", session_id="s2", daily_net_returns=None)
    result = tl.summarize(tl.read_trials(path)[0])
    winner = result["trials"][0]
    assert winner["variant"] == "winner" and winner["session_n_trials"] == 1
    assert winner["dsr"] < alone["trials"][0]["dsr"] and winner["bh_q_value"] > alone["trials"][0]["bh_q_value"]
    assert result["significant"] == 0 and result["n_trials"] == 61 and result["sessions"] == 2


def test_near_copies_do_not_shrink_the_bar(tmp_path: Path) -> None:
    path = tmp_path / "trials.jsonl"
    base = _returns(2.5)
    for i in range(30):
        _record(path, variant=f"copy {i}", daily_net_returns=base + 1e-6 * _returns(0.0, seed=i))
    result = tl.summarize(tl.read_trials(path)[0])
    assert result["sr_trials_std"] < 0.01  # they agree with each other, which proves nothing
    assert result["trials"][0]["dsr"] < 0.95


def test_damaged_lines_count_as_failed_trials(tmp_path: Path) -> None:
    path = tmp_path / "trials.jsonl"
    _record(path)
    with path.open("a", encoding="utf-8") as fh:
        fh.write('{"trial_id": "cut of')
    assert _record(path, variant="next")[1]
    records, unreadable = tl.read_trials(path)
    assert [r["variant"] for r in records] == ["ZEC 72h", "next"] and unreadable == 1
    assert tl.summarize(records, unreadable=unreadable)["n_trials"] == 3
    assert tl.summarize([])["trials"] == []


@pytest.mark.parametrize("bad", [{"return_class": "G"}, {"venue_scope": "mainnet"}, {"verdict": "maybe"}, {"variant": " "}])
def test_invalid_labels_are_refused(tmp_path: Path, bad: dict[str, str]) -> None:
    with pytest.raises(ValueError):
        _record(tmp_path / "trials.jsonl", **bad)
    assert not (tmp_path / "trials.jsonl").exists()


def test_hourly_returns_become_full_utc_days(tmp_path: Path) -> None:
    day = 24 * 3_600_000
    hours = np.arange(20_000 * day - 5 * 3_600_000, 20_003 * day, 3_600_000)  # five hours, then three full days
    np.savez(tmp_path / "sandbox.npz", hours_ms=hours, returns=np.full(len(hours), 0.001, dtype=np.float32))
    daily = tl.load_daily_returns(tmp_path / "sandbox.npz")
    assert daily.tolist() == pytest.approx([1.001**24 - 1.0] * 3, rel=1e-4)
    assert daily.index[0] == pd.Timestamp(20_000 * day, unit="ms", tz="UTC")
    gap = np.full(len(hours), 0.001)
    gap[40] = np.nan  # one hour without data must not turn into a finished day
    np.savez(tmp_path / "gap.npz", hours_ms=hours, returns=gap)
    with pytest.raises(ValueError, match="non-finite"):
        tl.load_daily_returns(tmp_path / "gap.npz")

    pd.DataFrame({"day": ["2026-01-02", "2026-01-01"], "ret": [0.02, 0.01]}).to_csv(tmp_path / "daily.csv", index=False)
    assert tl.load_daily_returns(tmp_path / "daily.csv").tolist() == [0.01, 0.02]
    pd.DataFrame({"day": ["2026-01-02", "2026-01-05"], "ret": [0.01, 0.02]}).to_csv(tmp_path / "equity.csv")
    assert tl.load_daily_returns(tmp_path / "equity.csv").tolist() == [0.01, 0.0, 0.0, 0.02]  # over a weekend
    pd.DataFrame({"day": ["2026-01-01"] * 2, "coin": ["A", "B"], "ret": [0.1, 0.2]}).to_csv(tmp_path / "cells.csv")
    with pytest.raises(ValueError, match="asset x day"):
        tl.load_daily_returns(tmp_path / "cells.csv")
    pd.DataFrame({"day": ["2026-01-01"], "pnl": [1.0]}).to_csv(tmp_path / "pnl.csv")
    with pytest.raises(ValueError, match="'ret' column"):
        tl.load_daily_returns(tmp_path / "pnl.csv")


def test_worktrees_share_the_journal_of_the_main_checkout(tmp_path: Path) -> None:
    main, worktree = tmp_path / "repo", tmp_path / "repo" / ".neira" / "wt"
    (main / ".git" / "worktrees" / "wt").mkdir(parents=True)
    worktree.mkdir(parents=True)
    (worktree / ".git").write_text(f"gitdir: {main / '.git' / 'worktrees' / 'wt'}\n", encoding="utf-8")
    expected = main.resolve() / ".neira" / "research-cache" / "trials.jsonl"
    assert tl.default_ledger_path(worktree).resolve() == expected
    assert tl.default_ledger_path(main).resolve() == expected
    ignored = (ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
    assert ".neira/" in ignored  # research notes never reach the public repository


def test_provenance_takes_the_selection_context(tmp_path: Path) -> None:
    path = tmp_path / "trials.jsonl"
    _record(path)
    trial = tl.summarize(tl.read_trials(path)[0])["trials"][0]
    base = {"code_sha256": "a" * 64, "data_sha256": "b" * 64, "config_sha256": "c" * 64, "submitted_at_ms": 1}
    context = {key: trial[key] for key in ("session_n_trials", "dsr", "bh_q_value")}
    assert ForwardProvenance(**base, **context).to_dict() == {**base, "build_sha": "", **context}
    assert ForwardProvenance(**base).dsr is None


def test_cli_records_summarises_and_audits(tmp_path: Path) -> None:
    ledger, strategy, returns = tmp_path / "trials.jsonl", tmp_path / "strategy.py", tmp_path / "r.csv"
    strategy.write_text(STRATEGY, encoding="utf-8")
    days = pd.date_range("2025-01-01", periods=365).strftime("%Y-%m-%d")
    pd.DataFrame({"day": days, "ret": _returns(3.0).to_numpy()}).to_csv(returns, index=False)

    def run(*args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run([sys.executable, str(CLI), *args], capture_output=True, text=True, check=False)

    record = (
        "record", "--session", "s1", "--return-class", "C", "--mechanism", "burst", "--variant", "ZEC 72h",
        "--venue-scope", "hl_live_pool_8feat", "--verdict", "refine", "--ledger", str(ledger),
    )  # fmt: skip
    added = run(*record, "--returns", str(returns), "--strategy", str(strategy), "--config-json", '{"coin": "ZEC"}')
    assert added.returncode == 0, added.stderr
    assert json.loads(added.stdout)["net_sharpe_ann"] == pytest.approx(3.0)
    assert run(*record, "--config-json", "[1]").returncode == 2

    summary = run("summary", "--ledger", str(ledger))
    assert summary.returncode == 0 and "1 trials in 1 families over 1 sessions; 1 pass" in summary.stdout
    assert json.loads(run("summary", "--json", "--ledger", str(ledger)).stdout)["n_trials"] == 1


def test_registry_audit_is_read_only(tmp_path: Path) -> None:
    sources = {"hl_a": STRATEGY, "hl_b": STRATEGY.replace("ZEC", "SOL"), "hl_c": STRATEGY.replace("hl_notional", "hl_trades")}
    for public_id, source in sources.items():
        (tmp_path / "models" / public_id).mkdir(parents=True)
        (tmp_path / "models" / public_id / "strategy.py").write_text(source, encoding="utf-8")
    models = [
        {"public_id": i, "status": "retired" if i == "hl_b" else "active", "promoted_at_utc": f"2026-12-0{n}"}
        for n, i in enumerate(sources, start=1)
    ]
    (tmp_path / "registry.json").write_text(json.dumps({"models": models}), encoding="utf-8")
    before = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    audit = tl.audit_registry(tmp_path)
    assert (audit["models"], audit["active_models"], audit["active_families"]) == (3, 2, 2)
    assert audit["shared_families"][0]["members"] == ["hl_a", "hl_b"]
    assert {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()} == before
