import json

import pytest

from hl_quant import hl_testnet_executor as ex
from hl_quant.diagnostics.execution_shadow import execution_shadow
from hl_quant.diagnostics.reconciliation import build_live_reconciliation_bridge_payload

SOURCE = ex.DEFAULT_COMPOSITE_CORE_SIGNAL_SOURCE
NOW = 1_800_000_000_000


def sample():
    reply = {"status": "ok", "response": {"data": {"statuses": [{"resting": {"oid": 4}}]}}}
    ref = {"decision_ms": NOW, "arrival_mids": {"BTC": 100}, "signal_source": SOURCE}
    row = {"mode": "testnet_live", "ts_ms": NOW, "execution_reference": ref,
           "orders": [{"order": {"coin": "BTC", "side": "buy", "sz": 2}, "response": reply}]}
    fill = {"coin": "BTC", "oid": 4, "tid": 3, "time": NOW + 10, "sz": "1", "side": "B",
            "px": "101", "fee": "0.05", "feeToken": "USDC"}
    snap = {"observed_at_ms": NOW + 100, "fills_cutoff_ms": NOW + 90, "all_mids": {"BTC": 110}, "fills": [fill], "fills_complete": True,
            "funding": [{"time": NOW + 20, "delta": {"usdc": "-3"}}], "open_orders": [{"coin": "BTC", "oid": 4}]}
    return row, snap


def replay(tmp_path, rows, snap):
    audit = tmp_path / "audit.jsonl"
    audit.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return execution_shadow(audit, snap, SOURCE)


def test_partial_match_separates_funding_and_protects_account_gate(tmp_path):
    row, snap = sample()
    f = snap["fills"][0]
    snap["fills"].extend([f, {**f, "coin": "ETH"}, {**f, "oid": 9}])
    shadow = replay(tmp_path, [row, {**row, "mode": "dry_run"}, {**row, "execution_reference": {}}], snap)
    r = shadow["7d"]
    assert r["partial"] == r["resting"] == r["fills"] == r["legacy_cycles"] == 1
    assert r["paper_mark_usd"] == 20 and r["live_mark_net_usd"] == pytest.approx(8.95)
    assert r["price_effect_usd"] == -1 and r["quantity_effect_usd"] == -10 and r["fee_usd"] == 0.05
    assert r["net_difference_usd"] == pytest.approx(-11.05)
    assert r["account_funding_usd"] == -3 and r["price_cost_bps"] == 100
    r["private"] = "sensitive"
    attr = tmp_path / "hl_testnet_attribution"
    attr.mkdir()
    (attr / "attribution.json").write_text(json.dumps({
        "execution_shadow": shadow, "signal_source": SOURCE, "paper_source": "xs_funding_shock_paper",
    }))
    bridge = build_live_reconciliation_bridge_payload(tmp_path)
    assert not bridge["data_completeness"]["comparable_sources"]
    assert bridge["matched_execution"]["fills"] == 1
    assert "sensitive" not in json.dumps(bridge)


@pytest.mark.parametrize("fault", ["fee", "arrival", "side", "overfill", "duplicate_oid", "incomplete", "missing_tid"])
def test_unknown_cost_is_not_zero(tmp_path, fault):
    row, snap = sample()
    f = snap["fills"][0]
    if fault == "fee":
        del f["fee"]
    if fault == "arrival":
        row["execution_reference"]["arrival_mids"].clear()
    if fault == "side":
        f["side"] = "A"
    if fault == "overfill":
        f["sz"] = 3
    if fault == "duplicate_oid":
        row["orders"] *= 2
    if fault == "incomplete":
        snap["fills_complete"] = False
    if fault == "missing_tid":
        del f["tid"]
    r = replay(tmp_path, [row], snap)["24h"]
    assert r["net_difference_usd"] is r["price_cost_bps"] is None


def test_rejections_are_separate_from_missing_or_unfilled_orders(tmp_path):
    row, snap = sample()
    snap["fills"] = []
    assert replay(tmp_path, [row], snap)["7d"]["price_cost_bps"] is None
    row["orders"][0]["response"]["response"]["data"]["statuses"] = [{"error": "ALO"}]
    other = {**row, "execution_reference": {**row["execution_reference"], "signal_source": "single"}}
    r = replay(tmp_path, [row, other, {**row, "orders": [], "idle_targets": {"BTC": "no_quote"}}], snap)["7d"]
    assert r["other_source_cycles"] == r["rejected"] == r["idle_targets"] == r["no_order_cycles"] == 1
    assert not r["accepted"] and r["net_difference_usd"] is None


def test_short_and_boundary(tmp_path):
    row, snap = sample()
    row["orders"][0]["order"]["side"] = "sell"
    snap["fills"][0].update(side="A", sz="2")
    snap["open_orders"] = []
    snap["fills_cutoff_ms"] = snap["observed_at_ms"] = NOW + 86_400_000
    result = replay(tmp_path, [row], snap)
    assert result["24h"]["cycles"] == 0
    assert result["7d"]["net_difference_usd"] == pytest.approx(1.95)


def test_private_reference_uses_actual_combiner_and_fresh_decision_prices(tmp_path, monkeypatch):
    mc = tmp_path / "meta.json"
    mc.write_text('{"active_core_target_weights":{"BTC":0.05}}')
    monkeypatch.setattr(ex, "micro_alpha_state_to_target_weights", lambda _: {"BTC": -0.02})
    trace = {}
    target = ex.resolve_executor_target_weights(None, None, signal_source=SOURCE, xs_meta_combiner_state_json=mc,
                                                micro_alpha_state_json=mc, component_trace=trace)
    assert target["BTC"] == pytest.approx(0.03)
    assert trace == {"xs_meta_combiner": {"BTC": 0.05}, "micro_alpha": {"BTC": -0.02}}

    class Fake:
        def __getattr__(self, key):
            return getattr(ex.DryRunAdapter(), key)

    account = ex.AccountSnapshot(equity_usd=10000, free_margin_usd=10000, positions_sz={}, open_orders=[], observed_at_ms=NOW)
    audit = tmp_path / "audit.jsonl"
    quotes = {"BTC": (100, 101, NOW), "ETH": (1, 2, NOW - 60_000)}
    ref = {"signal_source": SOURCE, "components": trace}
    for adapter in (Fake(), ex.DryRunAdapter()):
        result = ex.execute_rebalance_cycle(account, {}, {}, quotes, adapter, limits=ex.RiskLimits(),
                                            audit_log_path=audit, now_ms=NOW, execution_reference=ref)
        assert "execution_reference" not in result
    first, second = map(json.loads, audit.read_text().splitlines())
    assert first["execution_reference"]["arrival_mids"] == {"BTC": 100.5}
    assert "execution_reference" not in second


def test_exclude_concurrent_cycles_and_fills_even_if_markout_completed_later(tmp_path):
    row, snap = sample()
    late = {**row, "ts_ms": NOW + 95}
    newer = {**late, "execution_reference": {**row["execution_reference"], "decision_ms": NOW + 92}}
    snap["fills"].append({**snap["fills"][0], "time": NOW + 91, "tid": 6})
    r = replay(tmp_path, [row, late, newer], snap)["7d"]
    assert r["as_of_ms"] == NOW + 90
    assert r["cycles"] == r["fills"] == 1
    assert r["net_difference_usd"] == pytest.approx(-11.05)
    del snap["fills_cutoff_ms"]
    assert not replay(tmp_path, [row], snap)


def test_batch_rejection_keeps_other_costs_but_transport_failure_does_not(tmp_path):
    row, snap = sample()
    rejected = {"order": {"coin": "BTC"}, "response": {"status": "err", "response": "insufficient margin"}}
    row["orders"].append(rejected)
    r = replay(tmp_path, [row], snap)["24h"]
    assert r["accepted"] == r["rejected"] == 1 and r["unknown"] == 0
    assert r["net_difference_usd"] == pytest.approx(-11.05)
    rejected["status_unknown"] = True
    r = replay(tmp_path, [row], snap)["24h"]
    assert r["unknown"] == 1 and not r["rejected"] and r["price_cost_bps"] is None
