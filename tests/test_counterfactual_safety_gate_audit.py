"""Safety-gate audit: cooldown / TTL-blacklist and liquidity-floor rejections get +24h shadow outcomes.

They are scored in their own queue (``safety_audit_gates``) so the tunable-gate precision in
``rejected_counterfactual_24h`` is unchanged, and surface as ``safety_gate_audit_24h`` on
``/api/v1/diagnostics/gates``.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path

from hl_quant.hl_counterfactual import evaluate_counterfactuals
from hl_quant.hl_telemetry_diagnostics import (
    _STRATEGY_FOLDERS,
    build_gates_diagnostics_payload,
    record_gate_rejection,
)

T0_MS = int(datetime(2026, 12, 1, 0, 0, 0, tzinfo=timezone.utc).timestamp() * 1000)
H_MS = 3_600_000


def _write_json(path: Path, doc: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc), encoding="utf-8")


def _seed(tmp_path: Path) -> None:
    series = {
        # Blacklisted pair keeps paying: the blacklist cost real carry.
        "cex_dex_paper|ZEC|bybit|dir:short_hl": [[T0_MS + h * H_MS, 90.0] for h in range(1, 25)],
        # Thin-OI candidate collapses: the liquidity floor saved a loss.
        "cex_dex_paper|PONS|gate|dir:short_hl": [[T0_MS + h * H_MS, -20.0] for h in range(1, 25)],
        # Tunable rejection keeps its own queue.
        "cex_dex_paper|ETH|okx|dir:short_hl": [[T0_MS + h * H_MS, 80.0] for h in range(1, 25)],
        # Hard guards must never be scored, even with a paying series.
        "cex_dex_paper|SKHX|bybit|dir:short_hl": [[T0_MS + h * H_MS, 200.0] for h in range(1, 25)],
        "cex_dex_paper|DOGE|bybit|dir:short_hl": [[T0_MS + h * H_MS, 200.0] for h in range(1, 25)],
    }
    _write_json(
        tmp_path / "hl_counterfactual" / "rate_observations.json",
        {"observed_at_ms": T0_MS + 24 * H_MS, "series": series},
    )
    st: dict = {"last_tick_ms": T0_MS, "positions": {}}
    record_gate_rejection(st, ts_ms=T0_MS, symbol="ZEC", venue="bybit", apr_pct=110.0, reason="blacklisted_pair", detail="blacklisted", direction="short_hl", short_hl=True)
    record_gate_rejection(st, ts_ms=T0_MS, symbol="PONS", venue="gate", apr_pct=260.0, reason="min_other_oi_usd", detail="min_other_oi_usd:90000<250000", direction="short_hl", short_hl=True)
    record_gate_rejection(st, ts_ms=T0_MS, symbol="ETH", venue="okx", apr_pct=95.0, reason="ewma_gate", detail="ewma_spot_ratio=0.65<0.70", direction="short_hl", short_hl=True)
    record_gate_rejection(st, ts_ms=T0_MS, symbol="SKHX", venue="bybit", apr_pct=300.0, reason="book_mark_div", detail="oracle_div=40bps", direction="short_hl", short_hl=True)
    # A cooldown that co-failed with an oracle guard is not a policy-only rejection.
    record_gate_rejection(
        st,
        ts_ms=T0_MS,
        symbol="DOGE",
        venue="bybit",
        apr_pct=150.0,
        reason="carry_cooldown",
        detail="until_ms=1",
        direction="short_hl",
        short_hl=True,
        failed_gates=["carry_cooldown", "book_mark_div"],
    )
    folder = next(f for s, f in _STRATEGY_FOLDERS.items() if s == "cex_dex_paper")
    _write_json(tmp_path / folder / "state.json", st)


def test_safety_audit_scores_cooldown_and_liquidity_apart_from_tunable_gates(tmp_path: Path) -> None:
    _seed(tmp_path)

    res_1h = evaluate_counterfactuals(tmp_path, now_ms=T0_MS + H_MS)
    assert set(res_1h["pending_safety_audit"]) == {
        f"cex_dex_paper|ZEC|bybit|{T0_MS}",
        f"cex_dex_paper|PONS|gate|{T0_MS}",
    }
    assert set(res_1h["pending_gates"]) == {f"cex_dex_paper|ETH|okx|{T0_MS}"}

    res = evaluate_counterfactuals(tmp_path, now_ms=T0_MS + 25 * H_MS)
    assert res["pending_safety_audit_count"] == 0
    assert set(res["rejected_gates"]) == {f"cex_dex_paper|ETH|okx|{T0_MS}"}

    zec = res["safety_audit_gates"][f"cex_dex_paper|ZEC|bybit|{T0_MS}"]
    assert zec["reason"] == "cooldown"
    assert zec["audit_subreason"] == "blacklist"
    assert zec["gate_class"] == "safety"
    assert zec["cost_model"] == "base_rt"
    assert zec["verdict"] == "true_missed_alpha"
    assert zec["shadow_net_pnl_24h_bps"] == round(90.0 * 100.0 / 365.0 - 12.0, 2)

    pons = res["safety_audit_gates"][f"cex_dex_paper|PONS|gate|{T0_MS}"]
    assert pons["reason"] == "liquidity_gate"
    assert pons["audit_subreason"] == "min_oi"
    assert pons["cost_model"] == "base_rt_no_illiquidity_premium"
    assert pons["verdict"] == "saved_from_funding_mirage"

    # Already scored entries are not re-queued on the next run.
    again = evaluate_counterfactuals(tmp_path, now_ms=T0_MS + 26 * H_MS)
    assert again["pending_safety_audit_count"] == 0
    assert again["safety_audit_gates_count"] == 2


def test_gates_payload_reports_safety_audit_without_moving_tunable_precision(tmp_path: Path) -> None:
    _seed(tmp_path)
    evaluate_counterfactuals(tmp_path, now_ms=T0_MS + 25 * H_MS)

    payload = build_gates_diagnostics_payload(tmp_path, window="itd", limit=10)

    tunable = payload["rejected_counterfactual_24h"]
    assert {(i["symbol"], i["reason"]) for i in tunable["items"]} == {("ETH", "ewma_gate")}
    assert tunable["gate_precision_pct"] == 0.0

    audit = payload["safety_gate_audit_24h"]
    assert audit["gates"] == ["cooldown", "liquidity_gate"]
    assert audit["evaluated_count"] == 2
    cd = audit["by_reason"]["cooldown"]
    assert cd["evaluated_count"] == 1 and cd["missed_alpha_count"] == 1 and cd["missed_alpha_rate_pct"] == 100.0
    assert cd["subreasons"]["blacklist"]["missed_alpha_count"] == 1
    liq = audit["by_reason"]["liquidity_gate"]
    assert liq["missed_alpha_count"] == 0 and liq["saved_loss_bps"] > 0.0
    assert audit["by_strategy"]["cex_dex_paper"]["liquidity_gate"]["evaluated_count"] == 1
    assert {i["symbol"] for i in audit["items"]} == {"ZEC", "PONS"}
    assert {i["cost_model"] for i in audit["items"] if i["symbol"] == "PONS"} == {"base_rt_no_illiquidity_premium"}


def test_gates_payload_audit_block_is_empty_without_counterfactual_state(tmp_path: Path) -> None:
    payload = build_gates_diagnostics_payload(tmp_path, window="24h", limit=10)
    assert payload["safety_gate_audit_24h"] == {
        "gates": ["cooldown", "liquidity_gate"],
        "evaluated_count": 0,
        "by_reason": {},
        "by_strategy": {},
        "items": [],
    }
