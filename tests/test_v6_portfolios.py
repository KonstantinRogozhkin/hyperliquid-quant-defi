"""Five paper portfolios with an independent clock, history and research inputs."""

from dataclasses import fields
from pathlib import Path

import httpx
import numpy as np
import pandas as pd
import pytest

from hl_quant.autopilot.config import AutopilotConfig
from hl_quant.autopilot.portfolios import load_portfolio_specs, run_portfolio_ticks
from hl_quant.apps import v6_basis, v6_signals
from hl_quant.autopilot.portfolios.funding_study import funding_report, public_study
from hl_quant.autopilot.portfolios.spec import PortfolioConfigError, parse_portfolio, primary_policy
from hl_quant.autopilot.portfolios.v6_inputs import arm_inputs, prepare_sleeves
from hl_quant.autopilot.risk_budget import DAY_MS, PaperRiskPolicy, check_paper_book
from hl_quant.common.config_loader import load_yaml_config
from hl_quant.common.io import read_json_safe, write_json_atomic
from hl_quant.common.portfolio_store import portfolio_store
from hl_quant.common.v6_books import BASIS, CLV, NFRC, PRIVATE, SHOCK, V6_ARMS, VR
from hl_quant.portfolio.coin_risk import CoinRisk
from tests.live_fund import dec30_policy, live_fund_config

CONFIG = Path(__file__).resolve().parents[1] / "config"
SPECS = [s for s in load_portfolio_specs(CONFIG) if s.cohort == "v6"]
T = DAY_MS * 20500
MARKET = {
    "closes": {"BTC": list(range(100, 175))},
    "mids": {"BTC": 175.0, "ETH": 50.0},
    "funding": {"BTC": 0, "ETH": 0},
}


def test_exact_v5_control_and_limits_in_every_arm():
    assert tuple(s.id for s in sorted(SPECS, key=lambda s: s.arm or "")) == V6_ARMS
    live = primary_policy(CONFIG)
    for s in SPECS:
        assert not s.is_primary and s.enabled and s.capital_usd == 250000
        assert s.policy and not s.policy.allow_shadow_sleeves
        assert all(getattr(s.policy, f.name) == getattr(live, f.name) for f in fields(PaperRiskPolicy))
        assert s.policy.target_ann_vol_pct == 4 and s.policy.limit_holdings_vol
        assert s.policy.portable_alpha_overlay_cap == 0 and s.policy.reserve_floor == 0.05
        if s.arm == "A":
            assert s.policy == dec30_policy()  # frozen: the live fund has moved on since
        assert (BASIS in s.policy.quarantined_sleeves()) == (s.arm not in ("D", "E"))
    doc = load_yaml_config(CONFIG / "portfolios/v6_arbitrage.yaml")
    doc["selection"]["allowed"].append("options_vrp_paper")
    with pytest.raises(PortfolioConfigError):
        parse_portfolio(doc, "invalid")


def book(now: int, coin: str) -> dict:
    px = MARKET["mids"][coin]
    return {
        "equity_usd": 50000,
        "starting_capital_usd": 50000,
        "cum_costs_usd": 3,
        "last_tick_ms": now,
        "gross_notional_usd": 1000,
        "positions": {
            coin: {"coin": coin, "qty": 1000 / px, "last_mark_px": px, "opened_ms": T, "signed_notional_usd": 1000}
        },
    }


def test_v6_tick_risk_watch_and_replay_are_isolated(tmp_path):
    from hl_quant.hl_portfolio_compare import build_portfolio_compare_payload

    root = tmp_path
    for name in ("autopilot", "trial_a", "v5_study_control"):
        write_json_atomic(portfolio_store(root, name).state, {"untouched": True})
    for path, coin in [("hl_" + VR, "BTC"), ("hl_" + SHOCK, "ETH"), ("hl_" + CLV, "BTC"), (NFRC, "ETH")]:
        write_json_atomic(root / path / "state.json", book(T, coin))
    write_json_atomic(root / PRIVATE / "basis/state.json", {**book(T, "ETH"), "positions": []})
    before = {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}
    cfg = live_fund_config()
    for hour in (0, 1):
        result = run_portfolio_ticks(root, cfg, MARKET, SPECS, now_ms=T + hour * 3600000)
        assert {v["status"] for v in result.values()} == {"ok"}
    repeat = run_portfolio_ticks(root, cfg, MARKET, SPECS, now_ms=T + 3600000)
    assert {v["status"] for v in repeat.values()} == {"duplicate_tick_skipped"}
    report = public_study(root, "v6_study")
    assert report["complete"] and report["days"] == 0 and report["target_net_apr_pct"] == 27
    assert set(report["current"]) == set(V6_ARMS)
    a, b, c, d, e = [report["current"][key]["effective_pct"] for key in V6_ARMS]
    assert a[SHOCK] > 0 and a[CLV] > 0 and b[SHOCK] == b[CLV] == 0
    assert c[VR] > 0 and d[BASIS] > 0 and e[BASIS] == e[SHOCK] == e[CLV] == 0
    for spec in SPECS:
        store = portfolio_store(root, spec.id)
        assert len(pd.read_parquet(store.ticks)) == 2
        check_paper_book(
            root, now_ms=T + 3700000, mids={"BTC": 175, "ETH": 49}, portfolio_id=spec.id, policy=spec.policy
        )
        watch = read_json_safe(store.risk_watch)
        if spec.arm in ("A", "C"):
            assert set(watch["price_checkpoints"][VR]) == ({"ETH"} if spec.arm == "C" else {"BTC"})
    assert all(p.read_bytes() == data for p, data in before.items())
    assert not list(root.rglob(".v6-view-*"))
    assert build_portfolio_compare_payload(root, analytics={}, portfolio_specs=SPECS)["v6_study"] == report


def test_missing_nfrc_never_uses_vr_and_does_not_erase_funded_nav(tmp_path):
    frozen = tmp_path / "frozen"
    write_json_atomic(frozen / f"hl_{VR}/state.json", book(T, "BTC"))
    with arm_inputs(tmp_path, frozen, "v6_nfrc") as view:
        assert not (view / f"hl_{VR}/state.json").exists()
        with pytest.raises(ValueError, match="funded"):
            prepare_sleeves(view, "v6_nfrc", T, {}, {"sleeve_allocations_usd": {VR: 100}})


def test_pair_requires_both_books_and_executable_spread(monkeypatch):
    cand = dict(coin="ETH", cex_venue="bybit", direction="short_hl_long_cex", raw_basis_bps=100, basis_bps=100)
    monkeypatch.setattr(v6_basis, "fetch_dex_l2_book", lambda *a: ([(101, 200)], [(102, 200)]))
    for price, size, expected in ((100, 200, True), (100, 10, False), (100.8, 200, False)):
        monkeypatch.setattr(v6_basis, "fetch_cex_l2_book", lambda *a, p=price, n=size, **kw: ([(99, 200)], [(p, n)]))
        assert v6_basis.depth_ok(None, cand) is expected


def test_confirmed_wick_requires_filled_long_liquidation_and_hedges_beta(tmp_path):
    doc = {"positions": {"ETH": 100}, "nav_usd": 50000, "last_marks": {"ETH": 50}}
    btc = np.linspace(-0.02, 0.02, 60)
    risk = CoinRisk({"BTC": btc, "ETH": btc * 1.5})
    row = {"contract": "ETH_USDT", "time": T // 1000, "size": "1", "order_size": "-1", "fill_price": "49"}
    with httpx.Client(transport=httpx.MockTransport(lambda req: httpx.Response(200, json=[row]))) as client:
        target = v6_signals.weights("wick", doc, risk, client, T)
        assert target == pytest.approx({"ETH": 0.1, "BTC": -0.15})
        assert not v6_signals.confirmed(client, "ETH", T - 1000)
        row.update(size="-1", order_size="1")
        assert not v6_signals.weights("wick", doc, risk, client, T)
    for t, admitted in [(T, True), (T, False), (T + 3600000, False)]:
        v6_signals.mark_signal(state_dir=tmp_path, market=MARKET, now=t, target=target, admitted=admitted, signal_ms=T)
    state = read_json_safe(tmp_path / "state.json")
    assert not state["positions"] and state["cum_costs_usd"] == pytest.approx(15)
    assert state["equity_usd"] == pytest.approx(49985)


def test_matched_apr_is_not_shown_early(tmp_path):
    from test_v3_lab import _ticks

    for name in V6_ARMS:
        store = portfolio_store(tmp_path, name)
        write_json_atomic(store.state, {"last_tick_ms": 31 * DAY_MS, "net_equity_usd": 251550})
        _ticks(50.0).to_parquet(store.ticks)
    report = funding_report(tmp_path, 31 * DAY_MS, V6_ARMS)
    assert report["windows"]["7"]["v6_control"]["net_apr_pct"] is None
    result = report["windows"]["30"]["v6_control"]
    assert result["net_apr_pct"] == pytest.approx(7.3, abs=0.01)
    assert "delta_vs_reserve_usd" not in result


def test_nfrc_requires_ninety_matched_days_and_no_large_gaps(tmp_path):
    from hl_quant.apps.v6_evidence import nfrc_evidence

    now = T + 91 * DAY_MS
    times = np.arange(T, now, 3600000)
    for k, folder in enumerate([NFRC, Path(f"xs_rebalance_shadow__{VR}__linear_ema")]):
        path = tmp_path / folder / "ticks.parquet"
        path.parent.mkdir()
        ret = np.random.default_rng(66).normal(0.0001 if k == 0 else 0.0, 0.0002, len(times))
        df = pd.DataFrame({"tick_ms": times, "equity_usd": 50000 * np.cumprod(1.0 + ret)})
        df.to_parquet(path)
    assert nfrc_evidence(tmp_path, now)["eligible"]
    assert not nfrc_evidence(tmp_path, now - DAY_MS)["eligible"]
    df.drop(index=range(60, 68)).to_parquet(path)
    assert not nfrc_evidence(tmp_path, now)["eligible"]


def test_private_input_job_never_graduates_an_ineligible_source_or_advances_twice(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(v6_basis, "advance_basis", lambda *args: calls.append(1))
    source = tmp_path / "hl_forward_paper/state.json"
    doc = {
        "candidate_id": "SA2_WARD_CLUSTER_RV",
        "gate_ready": True,
        "last_tick_ms": T,
        "last_rebalance_ms": T,
        "traded_cycles": 12,
        "target_cycles": 12,
        "ann_sharpe": 3,
        "corr_with_pap": 0.21,
        "signal_version": 1,
    }
    write_json_atomic(source, {"candidates": [doc]})
    for _ in range(2):
        v6_signals.advance_inputs(tmp_path, MARKET, T)
    assert calls == [1]
    assert read_json_safe(source) == {"candidates": [doc]}
    assert not read_json_safe(tmp_path / PRIVATE / "ward/state.json")["admitted"]
    assert not read_json_safe(tmp_path / PRIVATE / "wick/state.json")["positions"]


def test_urgent_v6_cannot_write_fund_benchmark_or_shadow(tmp_path, monkeypatch):
    from hl_quant.autopilot.portfolios import runner

    spec = next(s for s in SPECS if s.id == "v6_nfrc")
    for file in (NFRC / "state.json", Path("hl_benchmarks/daily_closes.json")):
        write_json_atomic(tmp_path / file, book(T, "ETH"))

    def fake_tick(**kwargs):
        root = kwargs["data_root"]
        assert root != tmp_path
        assert kwargs["state_dir"] == portfolio_store(tmp_path, spec.id).root
        for file in (Path("hl_" + VR) / "state.json", Path("hl_benchmarks/daily_closes.json")):
            (root / file).write_text("{}")
        return {"status": "duplicate_tick_skipped"}

    monkeypatch.setattr(runner, "run_autopilot_tick", fake_tick)
    result = runner.run_portfolio_tick_live(tmp_path, AutopilotConfig(enforce_readiness_caps=False), spec, now_ms=T)
    assert result["status"] == "duplicate_tick_skipped"
    assert read_json_safe(tmp_path / NFRC / "state.json") == book(T, "ETH")
    assert read_json_safe(tmp_path / "hl_benchmarks/daily_closes.json") == book(T, "ETH")
