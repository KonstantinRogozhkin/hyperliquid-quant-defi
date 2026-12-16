"""The forward trial's scratch-ledger shortcuts must not change what a trial records."""

from contextlib import nullcontext
import shutil

import pandas as pd
import pytest

from hl_quant import hl_analytics_risk, hl_portfolio_netting as netting
from hl_quant.autopilot import trial as trial_mod
from hl_quant.autopilot.config import AutopilotConfig
from hl_quant.autopilot.risk_budget import DAY_MS, PaperRiskPolicy
from hl_quant.autopilot.tick import run_autopilot_tick
from hl_quant.common.io import read_json_safe, write_json_atomic
from hl_quant.storage import tick_commit

T0 = 20500 * DAY_MS + 3_600_000
MARKET = {
    "closes": {"BTC": [100.0 + i for i in range(75)], "ETH": [50.0 - i / 10 for i in range(75)]},
    "mids": {"BTC": 175.0, "ETH": 42.0},
    "funding": {"BTC": 10.0, "ETH": -5.0},
}


def _seed(root):
    """Child checkpoints with open positions, so every exposure branch reads real books."""
    write_json_atomic(
        root / "hl_cex_dex_paper/state.json",
        {
            "equity_usd": 100000,
            "cum_costs_usd": 40,
            "positions": {"BTC": {"hl_notional_usd": 30000, "cex_notional_usd": 30000, "hl_sign": -1}},
        },
    )
    write_json_atomic(
        root / "hl_stat_arb_paper/state.json",
        {
            "equity_usd": 50000,
            "closed_pairs_count": 3,
            "positions": {"p": {"coin_a": "BTC", "coin_b": "ETH", "sign_a": 1, "notional_a_usd": 5000, "notional_b_usd": 4000}},
        },
    )
    write_json_atomic(
        root / "hl_xs_funding_shock_paper/state.json",
        {"equity_usd": 60000, "cum_costs_usd": 15, "positions": {"ETH": {"signed_notional_usd": -9000}}},
    )
    write_json_atomic(
        root / "hl_hip3_paper/state.json",
        {
            "equity_usd": 40000,
            "positions": {"NVDA": {"short_symbol": "flx:NVDA", "long_symbol": "xyz:NVDA", "leg_notional_usd": 3000}},
        },
    )


def _files(directory):
    out = {}
    for path in sorted(p for p in directory.rglob("*") if p.is_file()):
        rel = str(path.relative_to(directory))
        out[rel] = pd.read_parquet(path) if path.suffix == ".parquet" else read_json_safe(path)
    return out


def _assert_same_tree(left, right):
    a, b = _files(left), _files(right)
    assert set(a) == set(b)
    for rel, value in a.items():
        if isinstance(value, pd.DataFrame):
            pd.testing.assert_frame_equal(value, b[rel], obj=rel)
        else:
            assert value == b[rel], rel


def _record(root, cfg, hours=3):
    for hour in range(hours):
        trial_mod.record_trial(root, root / "hl_autopilot", cfg, MARKET, T0 + hour * 3_600_000)


def test_trial_record_matches_durable_uncached_profile_ticks(tmp_path, monkeypatch):
    """Same inputs give the same summary, receipts and profile ledgers as the durable, uncached run."""
    cfg = AutopilotConfig(enforce_readiness_caps=True)
    fast, slow = tmp_path / "fast", tmp_path / "slow"
    _seed(fast)
    shutil.copytree(fast, slow)
    _record(fast, cfg)

    durable_tick = trial_mod.run_autopilot_tick

    def durable(**kwargs):
        assert kwargs.pop("durable") is False
        return durable_tick(**kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(trial_mod, "run_autopilot_tick", durable)
        patch.setattr(trial_mod, "frozen_exposure_cache", lambda root: nullcontext())
        _record(slow, cfg)

    summary = read_json_safe(fast / "hl_autopilot/forward_trial/summary.json")
    assert summary["status"] == "collecting"
    assert set(summary["profiles"]) == set(trial_mod.PROFILES)
    assert any(p["child_units"] for p in summary["profiles"].values())
    _assert_same_tree(fast / "hl_autopilot", slow / "hl_autopilot")


def test_trial_reads_child_books_and_readiness_once_for_all_profiles(tmp_path, monkeypatch):
    _seed(tmp_path)
    reads, payloads = [], []
    read_books = netting._read_child_sleeve_exposures
    build_payload = hl_analytics_risk.build_desk_analytics_payload

    def count_reads(root, *, include_hedges):
        reads.append(include_hedges)
        return read_books(root, include_hedges=include_hedges)

    def count_payloads(root, **kwargs):
        payloads.append(root)
        return build_payload(root, **kwargs)

    monkeypatch.setattr(netting, "_read_child_sleeve_exposures", count_reads)
    monkeypatch.setattr(hl_analytics_risk, "build_desk_analytics_payload", count_payloads)
    trial_mod.record_trial(tmp_path, tmp_path / "hl_autopilot", AutopilotConfig(enforce_readiness_caps=True), MARKET, T0)
    summary = read_json_safe(tmp_path / "hl_autopilot/forward_trial/summary.json")
    assert set(summary["profiles"]) == set(trial_mod.PROFILES)
    # Five profile ticks used to re-read every child book three times each (15 reads).
    assert sorted(reads) == [False, True]
    # The sleeve snapshot, readiness overlay included, is built once on the frozen copy.
    assert len(payloads) == 1 and payloads[0].name == "inputs"


def test_frozen_exposure_cache_is_scoped_copied_and_stat_checked(tmp_path, monkeypatch):
    _seed(tmp_path)
    other = tmp_path / "other"
    _seed(other)
    reads = []
    read_books = netting._read_child_sleeve_exposures

    def count_reads(root, *, include_hedges):
        reads.append(root)
        return read_books(root, include_hedges=include_hedges)

    monkeypatch.setattr(netting, "_read_child_sleeve_exposures", count_reads)
    extract = netting.extract_sleeve_exposures_per_usd
    expected = extract(tmp_path, cta_state={"weights": {"SOL": 0.2}})
    assert len(reads) == 1
    with netting.frozen_exposure_cache(tmp_path):
        first = extract(tmp_path, cta_state={"weights": {"SOL": 0.2}})
        first[0]["cex_dex_paper"]["BTC"] = 99.0
        first[1].clear()
        assert extract(tmp_path) == ({k: v for k, v in expected[0].items() if k != "crisis_cta"}, expected[1])
        assert first[0]["crisis_cta"] == {"SOL": 0.2}
        assert len(reads) == 2
        extract(other)
        assert len(reads) == 3
        # A replaced checkpoint is read again even inside the scope.
        write_json_atomic(tmp_path / "hl_cex_dex_paper/state.json", {"equity_usd": 100000, "positions": {}})
        assert "cex_dex_paper" not in extract(tmp_path)[0]
        assert len(reads) == 4
    extract(tmp_path)
    extract(tmp_path)
    assert len(reads) == 6


@pytest.mark.parametrize("hours", [1, 2])
def test_scratch_tick_publishes_identical_ledger_without_fsync(tmp_path, monkeypatch, hours):
    durable_dir, scratch_dir = tmp_path / "durable", tmp_path / "scratch"
    _seed(tmp_path)
    syncs = []
    real_sync = tick_commit._sync
    monkeypatch.setattr(tick_commit, "_sync", lambda path: (syncs.append(path), real_sync(path)))
    args = dict(data_root=tmp_path, cfg=AutopilotConfig(), risk_policy=PaperRiskPolicy())
    for hour in range(hours):
        now = T0 + hour * 3_600_000
        run_autopilot_tick(**args, state_dir=durable_dir, now_ms=now, market_snapshot=dict(MARKET))
        durable_syncs = len(syncs)
        assert durable_syncs > 0
        result = run_autopilot_tick(
            **args, state_dir=scratch_dir, now_ms=now, market_snapshot=dict(MARKET), durable=False
        )
        assert len(syncs) == durable_syncs
        syncs.clear()
        assert result["state"]["last_tick_ms"] == now
    assert sorted(p.name for p in scratch_dir.iterdir()) == sorted(p.name for p in durable_dir.iterdir())
    assert not (scratch_dir / ".pending-tick").exists()
    _assert_same_tree(durable_dir, scratch_dir)


def test_scratch_tick_failure_publishes_nothing(tmp_path, monkeypatch):
    from hl_quant.autopilot import tick as tick_mod

    _seed(tmp_path)
    directory = tmp_path / "scratch"
    args = dict(data_root=tmp_path, state_dir=directory, cfg=AutopilotConfig(), risk_policy=PaperRiskPolicy())
    run_autopilot_tick(**args, now_ms=T0, market_snapshot=dict(MARKET), durable=False)
    before = _files(directory)

    def fail(*args, **kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(tick_mod, "_append_tick_row", fail)
    with pytest.raises(RuntimeError):
        run_autopilot_tick(**args, now_ms=T0 + 3_600_000, market_snapshot=dict(MARKET), durable=False)
    assert sorted(p.name for p in directory.iterdir()) == sorted(before)
    _after = _files(directory)
    assert _after["state.json"] == before["state.json"]
