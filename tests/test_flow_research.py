"""Causal event selection and pessimistic marking in the isolated flow lab."""

import pandas as pd
import pytest

from hl_quant.alpha.flow_research import (
    FLOW,
    LIQUIDATIONS,
    SWEEPS,
    _flow_signals,
    _liq_signals,
    _sweep_signals,
    study_bars,
    study_sweeps,
)


def _flow() -> pd.DataFrame:
    rows = []
    for i, close in enumerate([100, 100, 100.1, 100.1, 100.1, 101, 101, 101, 101]):
        rows.append(("X", "HL", i * 5000, close, None, None))
        for venue in ("BYBIT", "OKX"):
            # Buy impulse with lagging HL, then sellers return while HL overshoots.
            buy, sell = {1: (90, 10), 2: (10, 90)}.get(i, (50, 50))
            rows.append(("X", venue, i * 5000, 100.02 if i else 100, buy, sell))
    return pd.DataFrame(rows, columns=["coin", "venue", "ts_ms", "close", "buy_usd", "sell_usd"])


def _events() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "coin": "X",
            "ts_ms": [i * 60_000 for i in range(9)],
            "close": [100, 100, 99, 99, 99, 100, 101, 102, 103],
            "open_interest": [200, 180, 190, 190, 190, 190, 190, 190, 190],
            "liq_buy_usd": 0,
            "liq_sell_usd": [0, 5000, 2000, 0, 0, 0, 0, 0, 0],
        }
    )


@pytest.mark.parametrize("flow", [True, False])
def test_bar_signals_are_prefix_causal_and_charge_both_sides(flow):
    frame, fn, names, step = (
        (_flow(), _flow_signals, FLOW, 5000) if flow else (_events(), _liq_signals, LIQUIDATIONS, 60000)
    )
    bars = fn(frame, step)
    for i in (1, 2):
        prefix = fn(frame[frame.ts_ms <= step * i], step)
        pd.testing.assert_frame_equal(prefix, bars.iloc[: i + 1])
    assert bars[names[0]].iloc[1] == 1
    assert bars[names[1]].iloc[2] == -1
    report = study_bars(frame.sample(frac=1, random_state=0), flow=flow, bar_ms=step)
    for name in names:
        assert report[name]["signals"] == report[name]["matched"] == 1
        stress = report[name]["stress"]
        assert [x["delay_ms"] for x in stress] == [step, step * 2, step * 3]
        for i, row in enumerate(stress):
            entry = i + 1 + (1 if name == names[0] else 2)
            side = 1 if name == names[0] else -1
            gross = side * (bars.close.iloc[entry + 3] / bars.close.iloc[entry] - 1) * 1e4
            assert row["mean_gross_bps"] == pytest.approx(gross, abs=1e-5)
            for cost in (5, 8, 10):
                assert row["mean_net_bps_by_cost_per_side"][str(cost)] == pytest.approx(gross - 2 * cost, abs=1e-5)


def test_no_backfill_late_joins_duplicate_or_disconnected_markouts():
    f = _flow()
    late = f[(f.venue != "BYBIT") | (f.ts_ms >= 5000)]
    assert not study_bars(late, flow=True, bar_ms=5000)[FLOW[0]]["signals"]
    missing = f[(f.venue != "HL") | (f.ts_ms != 15000)]
    r = study_bars(missing, flow=True, bar_ms=5000)[FLOW[0]]
    assert r["status"] == "incomplete_windows" and r["signals"] == 1 and not r["stress"]
    assert study_bars(f[f.venue != "OKX"], flow=True, bar_ms=5000)[FLOW[1]]["status"] == "unavailable"
    with pytest.raises(ValueError, match="duplicate"):
        study_bars(pd.concat([f, f]), flow=True, bar_ms=5000)


def test_walls_or_missing_oi_cannot_be_counted_as_forced_trades():
    assert study_bars(pd.DataFrame({"long_0_5_usd": [4000]}), flow=False)[LIQUIDATIONS[0]]["status"] == "unavailable"
    f = _events()
    f.loc[0, "open_interest"] = float("nan")
    assert not any(v["signals"] for v in study_bars(f, flow=False).values())


def _recording():
    books = [(0, 0, "l2Book", 99, 101, 100, 100), (2000, 2000, "l2Book", 99, 101, 100, 120)]
    books.extend((t, t, "bbo", 99, 101, 20, 20) for t in range(250, 9500, 250))
    b = pd.DataFrame(
        books, columns=["recv_ms", "book_time_ms", "source", "best_bid", "best_ask", "bid_usd5", "ask_usd5"]
    ).assign(coin="X")
    t = pd.DataFrame(
        {
            "coin": "X",
            "recv_ms": 1000,
            "trade_time_ms": 900,
            "side": "buy",
            "px": [101, 102],
            "tid": [1, 2],
            "notional_usd": [10, 11],
        }
    )
    return b.sort_values("recv_ms"), t


def test_sweeps_use_real_depth_two_clocks_and_directional_bbo():
    b, t = _recording()
    assert _sweep_signals(b, t)[SWEEPS[0]].iloc[-1] == -1
    r = study_sweeps(b, t)[SWEEPS[0]]
    assert r["matched"] == 1
    assert r["stress"][0]["mean_gross_bps"] == pytest.approx(-(101 / 99 - 1) * 1e4)
    assert study_sweeps(b[b.source == "bbo"], t)[SWEEPS[0]]["status"] == "unavailable"
    assert study_sweeps(b[b.source == "l2Book"], t)[SWEEPS[0]]["status"] == "unavailable"
    for bad in (t.assign(tid=1), t.assign(px=101), t.assign(recv_ms=2001), t.assign(trade_time_ms=0)):
        assert study_sweeps(b, bad)[SWEEPS[0]]["signals"] == 0
    b.loc[(b.source == "l2Book") & (b.recv_ms == 2000), ["best_ask", "ask_usd5"]] = [102, 30]
    assert _sweep_signals(b, t)[SWEEPS[1]].iloc[-1] == 1
    assert study_sweeps(b[~b.recv_ms.between(5000, 7500)], t)[SWEEPS[1]]["status"] == "incomplete_windows"


def test_long_holds_need_complete_paths():
    b, t = _recording()
    tail = b.iloc[[-1]].copy()
    ext = pd.concat([tail] * 300, ignore_index=True)
    ext["book_time_ms"] = ext["recv_ms"] = [10000 + i * 1000 for i in range(len(ext))]
    complete = pd.concat([b, ext])
    assert study_sweeps(complete, t, hold_ms=300_000)[SWEEPS[0]]["matched"] == 1
    assert (
        study_sweeps(complete[~complete.recv_ms.between(120_000, 130_000)], t, hold_ms=300_000)[SWEEPS[0]]["matched"]
        == 0
    )
    events = _events().reindex(range(40)).ffill()
    events["ts_ms"] = events.index * 60_000
    assert study_bars(events, flow=False, hold_bars=30)[LIQUIDATIONS[0]]["matched"] == 1
    assert not study_bars(events.drop(index=15), flow=False, hold_bars=30)[LIQUIDATIONS[0]]["matched"]


def test_capture_retains_depth_without_participant_or_exchange_ids(tmp_path, monkeypatch):
    from hl_quant.data import flow_capture

    bars = flow_capture.FlowBars({})
    bid, ask = {"px": "99", "sz": "1"}, {"px": "101", "sz": "2"}
    bars.ingest("HL", 100, {"channel": "l2Book", "data": {"coin": "BTC", "time": 99, "levels": [[bid], [ask]]}})
    bars.ingest("HL", 101, {"channel": "bbo", "data": {"coin": "BTC", "time": 100, "bbo": [bid, ask]}})
    trade = {
        "channel": "trades",
        "data": [
            {
                "coin": "BTC",
                "tid": 98765,
                "users": ["secret"],
                "hash": "secret",
                "side": "A",
                "px": "99",
                "sz": "0.25",
                "time": 102,
            }
        ],
    }
    for now in (103, 104):
        bars.ingest("HL", now, trade)
    bars.write_recording(tmp_path)
    tape = pd.read_parquet(tmp_path / "trades.parquet")
    assert tape.tid.tolist() == [0] and tape.side.tolist() == ["sell"]
    assert "secret" not in tape.to_json()
    books = pd.read_parquet(tmp_path / "l2_ticks.parquet")
    assert books.source.tolist() == ["l2Book", "bbo"]
    assert books.ask_usd5.iloc[0] == 202 and pd.isna(books.ask_usd5.iloc[1])
    monkeypatch.setattr(flow_capture, "MAX_RECORDING_ROWS", 3)
    with pytest.raises(ValueError, match="recording limit"):
        bars.ingest("HL", 105, {"channel": "bbo", "data": {"coin": "BTC", "time": 104, "bbo": [bid, ask]}})
