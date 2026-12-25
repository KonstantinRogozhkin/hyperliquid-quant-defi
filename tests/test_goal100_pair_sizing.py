"""Goal-100 pairs trade the book they were backtested with, and a changed signal gets a track of its own."""

from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from hl_quant.alpha.forward_paper import goal100_signals as sig
from hl_quant.alpha.forward_paper import tracker as fp
from hl_quant.alpha.forward_paper.goal100_catalog import load_goal100_catalog
from hl_quant.alpha.forward_paper.super_alpha_catalog import load_super_alpha_catalog
from hl_quant.alpha.forward_paper.venues import MarketSnapshot

SPECS = {s.candidate_id: s for s in load_goal100_catalog()[1]}
DAY = pd.Timestamp("2026-12-24", tz="UTC")


def _snap(**kw: Any) -> MarketSnapshot:
    base: dict[str, Any] = {
        "marks": {}, "funding_hourly": {}, "perp_daily": pd.DataFrame(), "venue_daily": pd.DataFrame(), "venue_health": {},
    }  # fmt: skip
    return MarketSnapshot(**{**base, **kw})


def _closes(name: str, series: dict[str, np.ndarray]) -> pd.DataFrame:
    n = len(next(iter(series.values())))
    days = pd.date_range(end=DAY - pd.Timedelta(days=1), periods=n, freq="D")
    return pd.concat([pd.DataFrame({"day": days, name: k, "close": v}) for k, v in series.items()], ignore_index=True)


def _walk(vol: float, seed: int, n: int = 200) -> np.ndarray:
    steps = np.random.default_rng(seed).choice([-1.0, 1.0], n - n % 2)
    return np.exp(np.cumsum(steps - steps.mean()) * vol)  # ends where it began


def _kas_algo(move: float) -> dict[str, float]:
    """KAS is about three times as volatile as ALGO; ``move`` is the last-day jump of KAS in log terms."""
    kas, algo = _walk(0.06, 1), _walk(0.02, 2)
    kas[-1] *= np.exp(move)
    spec = SPECS["W6_W6_A03__w6p_kas_algo_hmr120"]
    out = sig._kernel_vol_hedged_pair(spec, _snap(perp_daily=_closes("coin", {"KAS": kas, "ALGO": algo})), DAY)
    assert out is not None
    return out


def test_crypto_pair_keeps_the_vol_hedge_and_the_size_of_z() -> None:
    small, large = _kas_algo(0.2), _kas_algo(0.55)
    for w in (small, large):
        assert w["KAS"] < 0.0 < w["ALGO"]
        assert w["ALGO"] / -w["KAS"] > 2.0  # the calm leg is the larger one
    assert sum(map(abs, large.values())) == pytest.approx(1.0, abs=1e-4)
    assert sum(map(abs, small.values())) < 0.9


def test_cross_market_pair_is_not_left_net_short() -> None:
    hood = _walk(0.03, 3)
    hood[-1] *= 1.2
    snap = _snap(
        yf_daily=_closes("ticker", {"HOOD": hood}), perp_daily=_closes("coin", {"SOL": _walk(0.03, 4), "BTC": _walk(0.02, 5)})
    )
    spec = SPECS["W2_W2_A07__proxy_hood_solbtc_p3_mr"]
    w = sig._kernel_vol_hedged_pair(replace(spec, params={**spec.params, "hedge": None}), snap, DAY)
    assert w is not None and w["yf:HOOD"] < 0.0
    assert sum(w.values()) == pytest.approx(0.0, abs=1e-5)


def test_ranked_slice_trades_its_own_coins_and_nothing_when_they_are_missing() -> None:
    spec = SPECS["W5_W5_A07__s111_155_rc7_28_p2"]
    coins = load_goal100_catalog()[0]["hl_150"]
    frames = []
    for i, coin in enumerate(coins):  # hl_150 starts at rank 66, so the first 45 of its 90 coins are ranks 66-110
        px = _walk(0.02 + 0.0003 * i, 100 + i, 60)
        frames.append(_closes("coin", {coin: px}).assign(high=px * (1.01 + 0.01 * _walk(0.2, i, 60)), low=px * 0.99, quote_vol=1e9 / (i + 1)))
    full = pd.concat(frames, ignore_index=True)
    w = sig._kernel_cs_crypto_1d_factor(spec, _snap(perp_daily=full), DAY)
    assert w and set(w) <= set(coins[45:])
    top_only = full[full["coin"].isin(coins[:45])]
    assert sig._kernel_cs_crypto_1d_factor(spec, _snap(perp_daily=top_only), DAY) is None


# --------------------------------------------------------------------------------------------- restart of the track
PAIR = "W6_W6_A03__w6p_kas_algo_hmr120"
T0 = datetime(2026, 12, 24, 20, 50, tzinfo=timezone.utc)
STEP = timedelta(hours=4)
# 43 pairs of #486, then one Goal-100 and three SA2 stock strategies that read currency-only days as trading days.
RESTARTED = sorted(s.candidate_id for s in (*SPECS.values(), *load_super_alpha_catalog()[1]) if s.signal_version == 2)


def _ms(t: datetime) -> int:
    return int(t.timestamp() * 1000)


def _market(_cache: Path, _now: datetime) -> MarketSnapshot:
    kas, algo = _walk(0.06, 1), _walk(0.02, 2)
    kas[-1] *= np.exp(0.2)
    return _snap(
        perp_daily=_closes("coin", {"KAS": kas, "ALGO": algo}).assign(quote_vol=1e8), marks={"KAS": float(kas[-1]), "ALGO": float(algo[-1])},
        funding_hourly={"KAS": 0.0, "ALGO": 0.0},
    )  # fmt: skip


def _production_state(root: Path) -> tuple[Path, dict[str, Any], pd.DataFrame]:
    """State and ticks as version 1 left them: no ``signal_version``, ten good days, the pair past its gate."""
    out = root / fp.PAPER_DIR_NAME
    out.mkdir(parents=True)
    docs = [fp._pending_candidate_doc(s) for s in fp.CANDIDATE_SPECS]
    docs += [fp._pending_goal100_doc(s) for s in (*load_super_alpha_catalog()[1], *load_goal100_catalog()[1])]
    rows = []
    for n, doc in enumerate(docs):
        del doc["signal_version"]
        doc |= {
            "nav_usd": 25_000.0 + n, "maker_nav_usd": 25_010.0 + n, "rebalance_cycles": 9, "traded_cycles": 9, "status": "gate_ready",
            "gate_ready": True, "positions": {"KAS": -1_000.0}, "last_marks": {"KAS": 1.0}, "active_positions": 1, "ann_sharpe": 3.0,
            "first_tick_ms": _ms(T0 - 60 * STEP), "last_tick_ms": _ms(T0 - STEP), "last_rebalance_ms": _ms(T0 - STEP), "live_hours": 236.0,
        }  # fmt: skip
        rows += [
            {"ts_ms": _ms(T0 - k * STEP), "observed_at_utc": "x", "candidate_id": doc["candidate_id"], "nav_usd": 25_000.0 - k + (k % 6),
             "maker_nav_usd": 25_000.0, "price_pnl_usd": 0.0, "funding_pnl_usd": 0.0, "turnover_usd": 5.0, "gross_exposure_pct": 50.0,
             "active_positions": 1, "rebalanced": True}
            for k in range(60, 0, -1)
        ]  # fmt: skip
    state = {"schema": fp.FORWARD_PAPER_SCHEMA, "updated_at_utc": "2026-12-24T16:50:13Z", "candidates": docs}
    ticks = pd.DataFrame(rows)
    (out / fp.STATE_FILE_NAME).write_text(json.dumps(state), encoding="utf-8")
    ticks.to_parquet(out / fp.TICKS_FILE_NAME, index=False)
    return out, state, ticks


def _tick(root: Path, now: datetime) -> dict[str, dict[str, Any]]:
    return {c["candidate_id"]: c for c in fp.run_forward_paper_tick(root, now_utc=now, fetcher=_market)["candidates"]}


def _files(out: Path) -> dict[str, Any]:
    ticks = pd.read_parquet(out / fp.TICKS_FILE_NAME).sort_values(["ts_ms", "candidate_id"]).reset_index(drop=True)
    texts = {str(p.relative_to(out)): p.read_text(encoding="utf-8") for p in sorted(out.rglob("*.json"))}
    return {**texts, "ticks": ticks.to_json()}


def test_restart_archives_the_old_track_and_never_mixes_it(tmp_path: Path) -> None:
    out, old, old_ticks = _production_state(tmp_path)
    assert len(RESTARTED) == 47
    before = {c["candidate_id"]: c for c in old["candidates"]}

    # Until the first tick the site must not show the old result under the new description.
    view = {c["candidate_id"]: c for c in fp.build_forward_paper_view(tmp_path)["candidates"]}
    assert (view[PAIR]["status"], view[PAIR]["nav_usd"], view[PAIR]["gate_ready"]) == ("pending", 25_000.0, False)

    first = _tick(tmp_path, T0)
    ticks = pd.read_parquet(out / fp.TICKS_FILE_NAME)
    for cid in RESTARTED:
        assert json.loads((out / "archive" / f"{cid}@v1.json").read_text(encoding="utf-8")) == before[cid]
        moved = ticks[ticks["candidate_id"] == f"{cid}@v1"].assign(candidate_id=cid).reset_index(drop=True)
        assert moved.pop("signal_version").isna().all()
        pd.testing.assert_frame_equal(moved, old_ticks[old_ticks["candidate_id"] == cid].reset_index(drop=True))
        assert ticks.loc[ticks["candidate_id"] == cid, "ts_ms"].tolist() == [_ms(T0)]
        assert first[cid]["signal_version"] == 2 and first[cid]["live_hours"] == 0.0 and not first[cid]["gate_ready"]
        assert first[cid]["nav_usd"] == pytest.approx(25_000.0, abs=25.0)  # nothing but the entry fee
    assert len(list((out / "archive").iterdir())) == 47
    assert first[PAIR]["positions"].keys() == {"KAS", "ALGO"} and first[PAIR]["ann_sharpe"] is None

    second = _tick(tmp_path, T0 + STEP)
    for cid in set(before) - set(RESTARTED):  # the other 76 go on
        assert second[cid]["signal_version"] == 1 and second[cid]["first_tick_ms"] == before[cid]["first_tick_ms"]
        assert not (out / "archive" / f"{cid}@v1.json").exists()
    assert second[PAIR]["live_hours"] == 4.0 and second[PAIR]["traded_cycles"] == 1
    assert len(list((out / "archive").iterdir())) == 47
    row = next(c for c in fp.build_forward_paper_view(tmp_path)["candidates"] if c["candidate_id"] == PAIR)
    assert (row["signal_version"], row["live_hours"], row["status"]) == (2, 4.0, "tracking")
    assert not any("@v" in c["candidate_id"] for c in fp.build_forward_paper_view(tmp_path)["candidates"])


@pytest.mark.parametrize("fail_at", [1, 2, 47, 48, 49, 50, 51])
def test_interrupted_restart_is_finished_by_the_next_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fail_at: int) -> None:
    """47 archive files, ticks, state, then the ticks and the state of the tick itself: the write ``fail_at`` never lands."""
    clean, _, _ = _production_state(tmp_path / "clean")
    _tick(tmp_path / "clean", T0)
    out, _, old_ticks = _production_state(tmp_path / "broken")
    calls = 0

    def failing(write: Any) -> Any:
        def wrapped(*args: Any) -> None:
            nonlocal calls
            calls += 1
            if calls == fail_at:
                raise OSError("disk full")
            write(*args)

        return wrapped

    with monkeypatch.context() as m:
        m.setattr(fp, "write_json_atomic", failing(fp.write_json_atomic))
        m.setattr(fp, "write_parquet_atomic", failing(fp.write_parquet_atomic))
        with pytest.raises(OSError, match="disk full"):
            _tick(tmp_path / "broken", T0)
    assert len(pd.read_parquet(out / fp.TICKS_FILE_NAME)) >= len(old_ticks)
    _tick(tmp_path / "broken", T0)
    assert _files(out) == _files(clean)


def test_unreadable_state_is_set_aside_not_overwritten(tmp_path: Path) -> None:
    out, _, old_ticks = _production_state(tmp_path)
    broken = (out / fp.STATE_FILE_NAME).read_text(encoding="utf-8")[:-50]
    (out / fp.STATE_FILE_NAME).write_text(broken, encoding="utf-8")
    docs = _tick(tmp_path, T0)
    assert docs[PAIR]["traded_cycles"] == 1  # the old ticks are still under this id but belong to the old signal
    assert [p.read_text(encoding="utf-8") for p in out.glob("state.json.corrupt.*")] == [broken]
    assert len(pd.read_parquet(out / fp.TICKS_FILE_NAME)) == len(old_ticks) + 127


def test_a_second_replacement_of_the_same_version_keeps_both_records(tmp_path: Path) -> None:
    fp._archive_record(tmp_path, "x@v1", {"last_tick_ms": 1})
    fp._archive_record(tmp_path, "x@v1", {"last_tick_ms": 1})
    fp._archive_record(tmp_path, "x@v1", {"last_tick_ms": 2})
    assert sorted(p.name for p in tmp_path.iterdir()) == ["x@v1.2.json", "x@v1.json"]
