"""Counter-NMR V3: the second paper book of the ``nmr_hedge`` engine, next to H5 (``nmr_hedge_paper``)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient
import numpy as np
import pytest
from typer.testing import CliRunner

from hl_quant.api.app import create_app
from hl_quant.apps.nmr_hedge import NmrHedgeConfig, run_backtest, run_paper_tick
from hl_quant.apps.nmr_hedge.paper_ledger import _config_fingerprint, format_nmr_hedge_alert_html
from hl_quant.scheduling.specs import build_job_specs
from scripts.analytics import run_hl_nmr_hedge
from tests.test_nmr_hedge import _make_panel

ROOT = Path(__file__).resolve().parents[1]
H5, V3 = "nmr_hedge_paper", "nmr_hedge_v3_paper"


def _job_config(name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> NmrHedgeConfig:
    """The book the worker really runs: the command of the job, parsed by the script it starts."""
    spec = next(j for j in build_job_specs() if j.name == name)
    argv = [str(a) for a in spec.build_command(ROOT, tmp_path, False)]
    seen: list[NmrHedgeConfig] = []
    monkeypatch.setattr(run_hl_nmr_hedge, "run_paper_tick", lambda cfg, notify=False: seen.append(cfg) or {})
    res = CliRunner().invoke(run_hl_nmr_hedge.app, argv[argv.index("paper-tick"):])
    assert res.exit_code == 0, res.output
    return seen[0]


def test_v3_job_is_h5_with_a_margin_reserve(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    h5, v3 = _job_config(H5, tmp_path, monkeypatch), _job_config(V3, tmp_path, monkeypatch)
    assert (h5.cache_dir.name, v3.cache_dir.name) == ("hl_nmr_hedge", "hl_nmr_hedge_v3")
    changed = {k: v for k, v in vars(v3).items() if v != getattr(h5, k)}
    assert changed == {
        "nmr_hedge_mode": "funding_gated_reserve",
        "bybit_floor_headroom_mult": 3.0,
        "bybit_reserve_proxy_surplus_mult": 2.0,
        "cache_dir": v3.cache_dir,
    }
    # A new fingerprint makes the running book refuse its next tick: change it only together with a new forward.
    assert _config_fingerprint(h5) == "48e7938956339ee5"
    assert _config_fingerprint(v3) == "9dd5d7918d3c9406"


def test_v3_keeps_the_hedge_through_a_squeeze_that_switches_h5_off(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """NMR x3.9 within 20 days and all the way back: H5 is stopped at the floor and sits out the whole fall."""
    nmr = np.concatenate([np.linspace(14.0, 54.0, 120), np.linspace(54.0, 7.0, 240)])
    panel = _make_panel(360, nmr_prices=nmr, nmr_highs=nmr * 1.03, nmr_lows=nmr * 0.97)
    h5 = run_backtest(panel, _job_config(H5, tmp_path, monkeypatch), name="h5").summary
    v3 = run_backtest(panel, _job_config(V3, tmp_path, monkeypatch), name="v3").summary

    assert h5["disabled_floor_bars"] > 200 and h5["last_decision"]["nmr_target_short_qty"] == 0.0
    assert v3["disabled_floor_bars"] == 0 and v3["bybit"]["deleverage_events"] == 0 and v3["bybit"]["liquidated_bars"] == 0
    assert v3["active_hedge_pct"] == 100.0
    assert v3["avg_nmr_short_tokens"] < 84.1  # the price of the reserve
    assert v3["last_decision"]["nmr_target_short_qty"] > 40.0
    assert v3["total_pnl_usd"] > h5["total_pnl_usd"]


@pytest.fixture
def two_books(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The data root after both jobs followed ten days of a falling NMR."""
    nmr = np.linspace(7.0, 6.0, 200)
    for name in (H5, V3):
        cfg = _job_config(name, tmp_path, monkeypatch)
        for bars in (140, 200):
            run_paper_tick(cfg, panel=_make_panel(bars, nmr_prices=nmr[:bars]))
    return tmp_path / "paper"


def test_each_book_has_its_own_ledger_and_desk_row(two_books: Path) -> None:
    states = {d: json.loads((two_books / d / "state.json").read_text(encoding="utf-8")) for d in ("hl_nmr_hedge", "hl_nmr_hedge_v3")}
    shorts = {d: -s["bybit"]["positions_qty"]["NMR"] for d, s in states.items()}
    assert shorts["hl_nmr_hedge"] == 84.1
    assert 0.0 < shorts["hl_nmr_hedge_v3"] < 84.1

    (two_books / "hl_autopilot").mkdir()
    (two_books / "hl_autopilot" / "state.json").write_text('{"sleeve_allocations_usd": {"stat_arb_paper": 1000.0}}', encoding="utf-8")
    client = TestClient(create_app(data_root=two_books))
    an = client.get("/api/v1/analytics").json()
    rows = {r["id"]: r for r in an["leaderboard"]}
    assert rows[H5]["is_experimental"] is False and rows[V3]["is_experimental"] is True
    assert rows[H5]["capacity"]["allocated_usd"] == rows[V3]["capacity"]["allocated_usd"] == 0.0  # no money of the fund
    assert rows[V3]["pnl_bridge"]["net_total_pnl_usd"] != rows[H5]["pnl_bridge"]["net_total_pnl_usd"]
    assert {H5, V3} <= set(an["curves"])

    for sid, folder in ((H5, "hl_nmr_hedge"), (V3, "hl_nmr_hedge_v3")):
        detail = client.get(f"/api/v1/strategies/{sid}").json()
        short = next(p for p in detail["positions"] if p["key"] == "NMR:bybit")
        assert short["qty"] == -shorts[folder]
        assert {e["strategy_id"] for e in detail["updates"]} == {sid}


def test_api_returns_the_book_it_is_asked_for(two_books: Path) -> None:
    client = TestClient(create_app(data_root=two_books))
    default, v3 = client.get("/api/v1/nmr-hedge").json(), client.get(f"/api/v1/nmr-hedge?strategy={V3}").json()
    assert default == client.get(f"/api/v1/nmr-hedge?strategy={H5}").json()
    assert default["last_decision"]["nmr_hedge_mode"] == "funding_gated_proxy"
    assert v3["last_decision"]["nmr_hedge_mode"] == "funding_gated_reserve"
    assert client.get("/api/v1/nmr-hedge?strategy=../secrets").status_code == 422


@pytest.mark.parametrize(
    ("mode", "extra", "title"),
    [
        ("funding_gated_proxy", {}, "Counter-NMR Paper"),
        ("funding_gated_reserve", {}, "Counter-NMR V3 Paper"),
        ("funding_gated_reserve", {"grid": {"nmr_level": 1}}, "Counter-NMR V3 Grid Paper"),
    ],
)
def test_alert_names_its_book(mode: str, extra: dict[str, Any], title: str) -> None:
    state: dict[str, Any] = {"last_decision": {"nmr_hedge_mode": mode}, **extra}
    assert title in format_nmr_hedge_alert_html(state, ["reason"])
