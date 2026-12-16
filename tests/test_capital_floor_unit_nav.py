"""Unit-NAV capital-floor base: moving capital to another wallet must not read as a trading loss.

Observed live 2026-12-16 21:01 UTC: 500 USDC (+1 fee) were sent from the Testnet execution account
to the new MM wallet. Equity went 937.56 -> 436.56 and net deposits 1000 -> 499, so the same
$62.44 cumulative loss was divided by half the base (6.24% -> 12.51%), tripped ``capital_floor``
and latched the global circuit breaker HALTED although nothing was lost.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

import httpx
import pytest
from typer.testing import CliRunner

from hl_quant import hl_testnet_executor as ex
from hl_quant import hl_testnet_risk as risk
from hl_quant.hl_circuit_breaker import evaluate_global_circuit_breaker

ROOT = Path(__file__).resolve().parents[1]
NOW = 1_797_455_000_000
PRE_EQ = 937.558529
POST_EQ = 436.558529


def _acct(equity: float) -> ex.AccountSnapshot:
    return ex.AccountSnapshot(
        equity_usd=equity,
        free_margin_usd=equity,
        positions_sz={},
        open_orders=[],
        observed_at_ms=NOW,
        position_notional_usd={},
    )


def _audit(path: Path, rows: list[tuple[float, float]], *, mode: str = "testnet_live") -> Path:
    path.write_text(
        "".join(
            json.dumps({"ts_ms": NOW + i, "mode": mode, "equity_usd": eq, "capital_base_usd": flow}) + "\n"
            for i, (flow, eq) in enumerate(rows)
        ),
        encoding="utf-8",
    )
    return path


# ----------------------------------------------------------------- pure unit-NAV base


def test_withdrawal_keeps_loss_pct_instead_of_inflating_it():
    base = ex.unit_nav_capital_base(1_000.0, 1_000.0, 499.0, pre_flow_equity_usd=PRE_EQ)
    assert base == pytest.approx(1_000.0 * POST_EQ / PRE_EQ)
    assert ex.capital_loss_pct(POST_EQ, base) == pytest.approx(ex.capital_loss_pct(PRE_EQ, 1_000.0))
    # The old net-deposit base doubles the same dollar loss.
    assert ex.capital_loss_pct(POST_EQ, 499.0) == pytest.approx(12.5133, abs=1e-3)


def test_deposit_while_underwater_does_not_dilute_the_loss():
    base = ex.unit_nav_capital_base(1_000.0, 1_000.0, 1_900.0, pre_flow_equity_usd=900.0)
    assert base == pytest.approx(2_000.0)
    assert ex.capital_loss_pct(1_800.0, base) == pytest.approx(10.0)


def test_withdrawal_in_profit_keeps_a_positive_base():
    # Net deposits would go negative (1000 - 1100) and silently disable the floor.
    base = ex.unit_nav_capital_base(1_000.0, 1_000.0, -100.0, pre_flow_equity_usd=1_200.0)
    assert base == pytest.approx(1_000.0 * 100.0 / 1_200.0)
    assert ex.capital_loss_pct(100.0, base) == pytest.approx(0.0)


def test_unit_nav_base_fallbacks():
    # Unknown pre-flow equity: assume no PnL since, i.e. E_pre = current equity - delta.
    assert ex.unit_nav_capital_base(1_000.0, 1_000.0, 499.0, current_equity_usd=POST_EQ) == pytest.approx(
        1_000.0 * POST_EQ / PRE_EQ
    )
    # Ledger unreadable or no flow: unchanged.
    assert ex.unit_nav_capital_base(1_000.0, 1_000.0, None, pre_flow_equity_usd=PRE_EQ) == 1_000.0
    assert ex.unit_nav_capital_base(1_000.0, 1_000.0, 1_000.0, pre_flow_equity_usd=PRE_EQ) == 1_000.0
    # No equity at all: legacy dollar-for-dollar move.
    assert ex.unit_nav_capital_base(1_000.0, 1_000.0, 1_200.0) == pytest.approx(1_200.0)


def test_real_trading_loss_after_withdrawal_still_trips_the_floor():
    base = ex.unit_nav_capital_base(1_000.0, 1_000.0, 499.0, pre_flow_equity_usd=PRE_EQ)
    limits = ex.RiskLimits()
    common = {"high_water_mark_usd": 0.0, "capital_base_usd": 499.0, "capital_floor_base_usd": base}
    assert ex.check_kill_switch(_acct(POST_EQ), {}, {}, limits, **common) == []
    # A further ~4% loss of the remaining capital takes the unit-NAV loss past 10%.
    v = ex.check_kill_switch(_acct(415.0), {}, {}, limits, **common)
    assert len(v) == 1 and v[0].startswith("capital_floor:")
    # Without the floor base the net-deposit base keeps its old meaning.
    assert ex.check_kill_switch(_acct(POST_EQ), {}, {}, limits, high_water_mark_usd=0.0, capital_base_usd=499.0) == [
        "capital_floor:12.51%>=10.00%"
    ]


def test_executor_measures_floor_on_unit_nav_base_and_logs_net_deposits():
    base = ex.unit_nav_capital_base(1_000.0, 1_000.0, 499.0, pre_flow_equity_usd=PRE_EQ)
    res = ex.execute_rebalance_cycle(
        _acct(POST_EQ),
        {},
        {},
        {},
        ex.DryRunAdapter(),
        high_water_mark_usd=POST_EQ,
        now_ms=NOW,
        capital_base_usd=499.0,
        capital_floor_base_usd=base,
    )
    assert not any(str(v).startswith("capital_floor") for v in res.get("violations") or [])
    assert res["capital_base_usd"] == pytest.approx(499.0)  # equity-curve consumers read net deposits
    assert res["capital_floor_base_usd"] == pytest.approx(base, abs=1e-5)
    assert res["capital_loss_pct"] == pytest.approx(6.2441, abs=1e-3)


# ----------------------------------------------------------------- persisted probe state


def test_replay_from_audit_recovers_the_pre_withdrawal_loss(tmp_path: Path):
    audit = _audit(
        tmp_path / "audit.jsonl",
        [(1_000.0, 990.0), (1_000.0, PRE_EQ), (499.0, POST_EQ)],
    )
    # Dry-run and malformed rows are ignored.
    with audit.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({"mode": "dry_run", "equity_usd": 1.0, "capital_base_usd": 5.0}) + "\n")
        fh.write("not json\n")
    got = risk.replay_capital_floor_base(audit)
    assert got is not None
    assert got["capital_floor_base_usd"] == pytest.approx(1_000.0 * POST_EQ / PRE_EQ)
    assert got["net_external_flow_usd"] == pytest.approx(499.0)
    assert risk.replay_capital_floor_base(tmp_path / "missing.jsonl") is None


def test_resolve_seeds_from_audit_then_carries_later_flows(tmp_path: Path):
    state = tmp_path / risk.CAPITAL_FLOOR_STATE_NAME
    audit = _audit(tmp_path / "audit.jsonl", [(1_000.0, PRE_EQ), (499.0, POST_EQ)])
    base = risk.resolve_capital_floor_base(state, equity_usd=POST_EQ, cur_net_flow_usd=499.0, audit_log_path=audit)
    assert base == pytest.approx(1_000.0 * POST_EQ / PRE_EQ)
    stored = json.loads(state.read_text())
    assert stored["net_external_flow_usd"] == pytest.approx(499.0)
    assert stored["last_equity_usd"] == pytest.approx(POST_EQ)
    # Re-running with no new flow is idempotent.
    assert risk.resolve_capital_floor_base(state, equity_usd=POST_EQ, cur_net_flow_usd=499.0) == pytest.approx(base)
    # A later 200 deposit is priced at the last stored equity.
    after = risk.resolve_capital_floor_base(state, equity_usd=POST_EQ + 200.0, cur_net_flow_usd=699.0)
    assert after == pytest.approx(base * (POST_EQ + 200.0) / POST_EQ)
    assert ex.capital_loss_pct(POST_EQ + 200.0, after) == pytest.approx(6.2441, abs=1e-3)


def test_resolve_on_ledger_outage_keeps_base_and_persists_nothing(tmp_path: Path):
    state = tmp_path / risk.CAPITAL_FLOOR_STATE_NAME
    risk.resolve_capital_floor_base(state, equity_usd=PRE_EQ, cur_net_flow_usd=1_000.0)
    before = state.read_text()
    got = risk.resolve_capital_floor_base(state, equity_usd=POST_EQ, cur_net_flow_usd=None)
    assert got == pytest.approx(1_000.0)
    assert state.read_text() == before
    # Read-only callers (the executor) never write.
    fresh = tmp_path / "ro.json"
    assert risk.resolve_capital_floor_base(fresh, equity_usd=PRE_EQ, cur_net_flow_usd=1_000.0, persist=False) == 1_000.0
    assert not fresh.exists()
    # Nothing known at all: callers fall back to net deposits.
    assert risk.resolve_capital_floor_base(tmp_path / "none.json", equity_usd=PRE_EQ, cur_net_flow_usd=None) is None


def test_capital_floor_fields_report_net_deposits_and_unit_nav_base():
    base = 1_000.0 * POST_EQ / PRE_EQ
    out = risk.capital_floor_fields(POST_EQ, 499.0, capital_floor_base_usd=base)
    assert out["capital_base_usd"] == pytest.approx(499.0)
    assert out["capital_floor_base_usd"] == pytest.approx(base, abs=1e-5)
    assert out["capital_loss_pct"] == pytest.approx(6.2441, abs=1e-3)
    assert out["capital_floor_headroom_pct"] == pytest.approx(3.7559, abs=1e-3)


# ----------------------------------------------------------------- end to end: probe + breaker


def test_probe_after_transfer_to_own_wallet_does_not_halt_the_desk(tmp_path: Path, monkeypatch):
    sys.path.insert(0, str(ROOT / "scripts" / "analytics"))
    import importlib

    probe = importlib.import_module("run_hl_testnet_risk_probe")
    ledger = [
        {"time": NOW - 10_000_000, "delta": {"type": "deposit", "usdc": "1000.0"}},
        {
            "time": NOW - 1_000,
            "delta": {
                "type": "send",
                "user": "0xtest",
                "destination": "0xmm",
                "sourceDex": "",
                "destinationDex": "",
                "token": "USDC",
                "amount": "500.0",
                "usdcValue": "500.0",
                "fee": "1.0",
            },
        },
    ]

    def handler(req: httpx.Request) -> httpx.Response:
        assert req.url.host == "api.hyperliquid-testnet.xyz"
        assert req.url.path == "/info"
        t = json.loads(req.content)["type"]
        if t == "clearinghouseState":
            return httpx.Response(
                200,
                json={
                    "marginSummary": {"accountValue": str(POST_EQ), "totalMarginUsed": "0"},
                    "withdrawable": str(POST_EQ),
                    "assetPositions": [],
                },
            )
        if t == "userNonFundingLedgerUpdates":
            start = int(json.loads(req.content).get("startTime") or 0)
            return httpx.Response(200, json=[r for r in ledger if r["time"] >= start])
        if t == "metaAndAssetCtxs":
            return httpx.Response(200, json=[{"universe": []}, []])
        return httpx.Response(200, json=[])

    real_client = httpx.Client
    monkeypatch.setattr(probe.httpx, "Client", lambda **kw: real_client(transport=httpx.MockTransport(handler)))
    monkeypatch.setenv("HL_TESTNET_ACCOUNT_ADDRESS", "0xtest")
    data = tmp_path / "paper"
    data.mkdir()
    hwm = data / "hl_testnet_hwm.json"
    ex.save_high_water_mark(hwm, PRE_EQ, net_external_flow_usd=1_000.0, last_equity_usd=PRE_EQ)
    _audit(data / "hl_testnet_audit.jsonl", [(1_000.0, PRE_EQ)])
    out = data / "hl_testnet_risk" / "latest.json"
    res = CliRunner().invoke(probe.app, ["--hwm-state", str(hwm), "--output-json", str(out)])
    assert res.exit_code == 0, res.output
    snap = json.loads(out.read_text())
    assert snap["capital_base_usd"] == pytest.approx(499.0)
    assert snap["capital_loss_pct"] == pytest.approx(6.2441, abs=1e-2)
    assert snap["capital_floor_headroom_pct"] > 3.0
    assert (data / risk.CAPITAL_FLOOR_STATE_NAME).is_file()
    cb = evaluate_global_circuit_breaker(data, now_ms=NOW)
    assert not any(r.get("code") == "capital_floor_breach" for r in cb.get("reasons") or [])
