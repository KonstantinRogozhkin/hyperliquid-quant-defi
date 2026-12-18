"""Restating the xyz:SNXX reverse-split phantom (-$199.6, 2026-12-08) out of paper-MM history."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from hl_quant import hl_mm_avellaneda_stoikov as mm
from hl_quant.mm_paper_corrections import MM_PAPER_CORRECTIONS, apply_mm_paper_corrections
from hl_quant.apps.mm_paper import tick as mm_paper_tick_app

SNXX = MM_PAPER_CORRECTIONS[0]
T = SNXX.tick_ms


def _seed(out: Path, *, snxx_mtm: float = -199.6069, booking_pnl: float = -204.9131) -> None:
    """Prod shape on 2026-12-16: SNXX carries the phantom, HYPE a real loss, ticks span the split."""
    out.mkdir(parents=True, exist_ok=True)
    summaries = {
        "xyz:SNXX": {
            "coin": "xyz:SNXX",
            "cum_inventory_mtm_usd": snxx_mtm,
            "cum_spread_capture_usd": 0.0846,
            "net_pnl_usd": round(snxx_mtm - 0.0485, 4),
            "inventory_usd": 0.0,
        },
        "HYPE": {"coin": "HYPE", "cum_inventory_mtm_usd": -2.7332, "net_pnl_usd": -10.1837},
    }
    tot = sum(s["net_pnl_usd"] for s in summaries.values())
    doc = {
        "mode": "paper_queue",
        "starting_capital_usd": 10_000.0,
        "equity_usd": round(10_000.0 + tot, 2),
        "net_pnl_usd": round(tot, 4),
        "summaries": summaries,
    }
    (out / "summary.json").write_text(json.dumps(doc), encoding="utf-8")
    pd.DataFrame(
        {
            "tick_ms": [T - 900_000, T, T + 900_000],
            "observed_at_utc": ["2026-12-08 01:27 UTC", "2026-12-08 01:42 UTC", "2026-12-08 01:57 UTC"],
            "equity_usd": [9972.04, 9767.13, 9770.26],
            "tick_pnl_usd": [0.1, booking_pnl, 0.0],
        }
    ).to_parquet(out / "ticks.parquet", index=False)


def _read(out: Path) -> tuple[dict, pd.DataFrame]:
    return json.loads((out / "summary.json").read_text(encoding="utf-8")), pd.read_parquet(out / "ticks.parquet")


def test_restates_summary_and_ticks(tmp_path: Path) -> None:
    _seed(tmp_path)

    changed = apply_mm_paper_corrections(tmp_path)

    assert changed == [f"{SNXX.id}:ticks", f"{SNXX.id}:summary"]
    doc, ticks = _read(tmp_path)
    snxx = doc["summaries"]["xyz:SNXX"]
    assert snxx["cum_inventory_mtm_usd"] == pytest.approx(0.0, abs=1e-9)
    assert snxx["net_pnl_usd"] == pytest.approx(-0.0485)
    assert doc["summaries"]["HYPE"]["net_pnl_usd"] == pytest.approx(-10.1837)  # real losses stay
    assert doc["net_pnl_usd"] == pytest.approx(-0.0485 - 10.1837)
    assert doc["equity_usd"] == pytest.approx(10_000.0 - 0.0485 - 10.1837, abs=0.01)

    assert ticks["equity_usd"].tolist() == pytest.approx([9972.04, 9966.74, 9969.87], abs=0.01)
    assert ticks["tick_pnl_usd"].tolist() == pytest.approx([0.1, -5.3062, 0.0], abs=1e-4)


def test_second_run_changes_nothing(tmp_path: Path) -> None:
    _seed(tmp_path)
    apply_mm_paper_corrections(tmp_path)
    doc1, ticks1 = _read(tmp_path)

    assert apply_mm_paper_corrections(tmp_path) == []

    doc2, ticks2 = _read(tmp_path)
    assert doc2 == doc1
    pd.testing.assert_frame_equal(ticks2, ticks1)


def test_half_applied_state_finishes_without_double_counting(tmp_path: Path) -> None:
    """A crash after the ticks fix but before the summary fix: the rerun fixes only the summary."""
    _seed(tmp_path, booking_pnl=-5.3062)  # ticks already restated
    ticks_before = pd.read_parquet(tmp_path / "ticks.parquet")

    assert apply_mm_paper_corrections(tmp_path) == [f"{SNXX.id}:summary"]
    pd.testing.assert_frame_equal(pd.read_parquet(tmp_path / "ticks.parquet"), ticks_before)


def test_other_amount_is_left_alone(tmp_path: Path) -> None:
    """If SNXX traded again (or the files are someone else's), nothing is guessed."""
    _seed(tmp_path, snxx_mtm=-12.5, booking_pnl=-3.0)
    doc_before, ticks_before = _read(tmp_path)

    assert apply_mm_paper_corrections(tmp_path) == []

    doc_after, ticks_after = _read(tmp_path)
    assert doc_after == doc_before
    pd.testing.assert_frame_equal(ticks_after, ticks_before)


def test_missing_files_are_a_no_op(tmp_path: Path) -> None:
    assert apply_mm_paper_corrections(tmp_path / "absent") == []


def test_paper_tick_applies_the_restatement(tmp_path: Path) -> None:
    """The prod writer runs it before loading state, so the next tick persists restated totals."""
    _seed(tmp_path / "hl_mm_paper_queue")
    keep = {"xyz:NVDA": ([(99.96, 100.0)], [(100.04, 100.0)])}

    res = mm.run_mm_paper_queue_tick(
        tmp_path,
        coins=("xyz:NVDA",),
        snapshots=keep,
        params=mm.ASParams.retargeted_hip3_growth(),
        now_ms=T + 8 * 86_400_000,
        out_subdir="hl_mm_paper_queue",
    )

    assert res["summaries"]["xyz:SNXX"]["cum_inventory_mtm_usd"] == pytest.approx(0.0, abs=1e-9)
    assert res["net_pnl_usd"] > -15.0
    ticks = pd.read_parquet(tmp_path / "hl_mm_paper_queue" / "ticks.parquet")
    assert ticks.loc[ticks["tick_ms"] == T, "tick_pnl_usd"].item() == pytest.approx(-5.3062, abs=1e-4)


def test_script_restates_history_when_no_coin_is_eligible(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Prod 2026-12-16: AUTO found no eligible coin, so the job exited before any MM tick function ran."""
    from typer.testing import CliRunner

    import scripts.analytics.run_hl_mm_paper_tick as mm_tick

    _seed(tmp_path / "hl_mm_paper_queue")
    monkeypatch.setattr(mm_paper_tick_app, "_fetch_hip3_markets_safe", lambda _client: [])
    monkeypatch.setattr(mm_tick.mm, "discover_mm_target_coins", lambda *_a, **_kw: ())
    monkeypatch.setattr(mm_tick.onchain, "load_h2_liq_wall_biases", lambda _d: {})
    monkeypatch.setattr(mm_tick.onchain, "load_h6_mark_oracle_biases", lambda _d: {})
    monkeypatch.setattr(mm_paper_tick_app, "load_liq_cascade_biases", lambda _d: {})

    res = CliRunner().invoke(mm_tick.app, ["--data-root", str(tmp_path), "--coins", "AUTO"])

    assert res.exit_code == 0, res.output
    payload = json.loads(res.stdout.strip())
    assert payload["status"] == "no_eligible_coins"
    assert payload["equity_usd"] == pytest.approx(10_000.0 - 0.0485 - 10.1837, abs=0.01)
    doc, ticks = _read(tmp_path / "hl_mm_paper_queue")
    assert doc["summaries"]["xyz:SNXX"]["cum_inventory_mtm_usd"] == pytest.approx(0.0, abs=1e-9)
    assert ticks.loc[ticks["tick_ms"] == T, "tick_pnl_usd"].item() == pytest.approx(-5.3062, abs=1e-4)


def test_idle_run_marks_summary_and_next_tick_clears_it(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """No eligible coin: the summary says why and is refreshed, so freshness SLA does not read it as a stall."""
    from typer.testing import CliRunner

    import scripts.analytics.run_hl_mm_paper_tick as mm_tick

    out = tmp_path / "hl_mm_paper_queue"
    _seed(out)
    monkeypatch.setattr(mm_paper_tick_app, "_fetch_hip3_markets_safe", lambda _client: [])
    monkeypatch.setattr(mm_tick.mm, "discover_mm_target_coins", lambda *_a, **_kw: ())
    monkeypatch.setattr(mm_tick.onchain, "load_h2_liq_wall_biases", lambda _d: {})
    monkeypatch.setattr(mm_tick.onchain, "load_h6_mark_oracle_biases", lambda _d: {})
    monkeypatch.setattr(mm_paper_tick_app, "load_liq_cascade_biases", lambda _d: {})

    res = CliRunner().invoke(mm_tick.app, ["--data-root", str(tmp_path), "--coins", "AUTO"])

    assert res.exit_code == 0, res.output
    doc, _ = _read(out)
    assert doc["idle_reason"] == "no_eligible_coins"
    assert doc["idle_checked_at_ms"] > 0
    assert doc["summaries"]["HYPE"]["net_pnl_usd"] == pytest.approx(-10.1837)  # state itself is untouched

    keep = {"xyz:NVDA": ([(99.96, 100.0)], [(100.04, 100.0)])}
    res2 = mm.run_mm_paper_queue_tick(
        tmp_path,
        coins=("xyz:NVDA",),
        snapshots=keep,
        params=mm.ASParams.retargeted_hip3_growth(),
        now_ms=T + 8 * 86_400_000,
        out_subdir="hl_mm_paper_queue",
    )
    assert "idle_reason" not in res2
    assert "idle_reason" not in _read(out)[0]
