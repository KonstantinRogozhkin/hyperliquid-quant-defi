"""Unit and integration tests for Architecture v2.2 Pillar 3: ShadowRunner & ForwardJudgePromoter (ADR-002)."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

import pytest

from hl_quant.execution_core import L2TopBook
from hl_quant.hl_testnet_executor import AssetSpec, RiskLimits
from hl_quant.instrument_registry import EligibilityPolicy, InstrumentRegistry
from hl_quant.shadow_runner import (
    CONTROL_VARIANT_ID,
    ForwardJudgePromoter,
    ParameterBundle,
    ParameterStore,
    PromotionPolicy,
    SECURITY_PROTECTED_KEYS,
    ShadowRunner,
    _compute_paired_tstat,
)


# --------------------------------------------------------------------------- Helpers


def _sample_meta() -> dict[str, AssetSpec]:
    return {
        "BTC": AssetSpec(coin="BTC", sz_decimals=4, max_leverage=20, only_isolated=False),
        "ETH": AssetSpec(coin="ETH", sz_decimals=3, max_leverage=20, only_isolated=False),
        "WLFI": AssetSpec(coin="WLFI", sz_decimals=1, max_leverage=5, only_isolated=False),
    }


def _make_books(
    btc_mid: float,
    eth_mid: float,
    ts_ms: int,
    *,
    bid_usd1: float = 1_000.0,
    ask_usd1: float = 1_000.0,
    top5_depth_usd: float = 200_000.0,
    include_wlfi: bool = False,
) -> dict[str, L2TopBook]:
    books: dict[str, L2TopBook] = {
        "BTC": L2TopBook(
            coin="BTC",
            best_bid=btc_mid - 2.0,
            best_ask=btc_mid + 2.0,
            bid_usd1=bid_usd1,
            ask_usd1=ask_usd1,
            top5_depth_usd=top5_depth_usd,
            ts_ms=ts_ms,
        ),
        "ETH": L2TopBook(
            coin="ETH",
            best_bid=eth_mid - 0.10,
            best_ask=eth_mid + 0.10,
            bid_usd1=bid_usd1,
            ask_usd1=ask_usd1,
            top5_depth_usd=top5_depth_usd,
            ts_ms=ts_ms,
        ),
    }
    if include_wlfi:
        books["WLFI"] = L2TopBook(
            coin="WLFI",
            best_bid=0.2000,
            best_ask=0.2002,
            bid_usd1=500.0,
            ask_usd1=500.0,
            top5_depth_usd=5_000.0,
            ts_ms=ts_ms,
        )
    return books


def _crossing_trades_for_books(books: dict[str, L2TopBook], ts_ms: int) -> dict[str, list[dict[str, Any]]]:
    """Generate two-sided trade prints that sweep both bid and ask so resting ALO orders fill cleanly."""
    out: dict[str, list[dict[str, Any]]] = {}
    for coin, b in books.items():
        # Trade slightly below bid (fills resting buy ALO) and slightly above ask (fills resting sell ALO).
        out[coin] = [
            {"px": b.best_bid * 0.9999, "sz": 100.0, "side": "A", "time": ts_ms},
            {"px": b.best_ask * 1.0001, "sz": 100.0, "side": "B", "time": ts_ms},
        ]
    return out


def _sample_registry() -> InstrumentRegistry:
    reg = InstrumentRegistry(
        default_policy=EligibilityPolicy(
            min_oi_usd=10_000_000.0,
            min_day_vol_usd=10_000_000.0,
            max_impact_spread_bps=12.0,
            require_impact_spread=True,
        )
    )
    reg.ingest_hypercore_ctxs(
        {
            "BTC": {"mark_px": 100_000.0, "oi_usd": 500_000_000.0, "day_vol_usd": 900_000_000.0, "impact_spread_bps": 1.2},
            "ETH": {"mark_px": 2_500.0, "oi_usd": 300_000_000.0, "day_vol_usd": 600_000_000.0, "impact_spread_bps": 2.0},
            "WLFI": {"mark_px": 0.2001, "oi_usd": 1_500_000.0, "day_vol_usd": 800_000.0, "impact_spread_bps": None},
        }
    )
    return reg


# --------------------------------------------------------------------------- 1. ParameterBundle & Security Guard


def test_parameter_bundle_rejects_all_security_protected_keys_and_nesting() -> None:
    expected_keys = {
        "testnet_api_url",
        "api_url",
        "base_url",
        "hl_enable_testnet_execution",
        "enable_testnet_execution",
        "hl_allow_mainnet_micro_execution",
        "require_agent_wallet",
        "manual_ack_required",
        "max_capital_loss_pct",
        "hl_auth_secret",
        "hl_admin_wallets",
        "hl_metrics_bearer_token",
        "private_key",
        "account_address",
    }
    assert expected_keys.issubset(SECURITY_PROTECTED_KEYS)

    for key in sorted(expected_keys):
        # Exact key
        with pytest.raises(ValueError, match="security_protected_parameter:"):
            ParameterBundle(strategy_id="xs_alpha", config_version="v1", params={key: "bad"})
        # Case-insensitive uppercase + prefix/suffix substring
        mutated_key = f"CUSTOM_{key.upper()}_OVERRIDE"
        with pytest.raises(ValueError, match="security_protected_parameter:"):
            ParameterBundle(strategy_id="xs_alpha", config_version="v1", params={mutated_key: True})

    # Nested dict & list bypass attempts must also fail closed
    with pytest.raises(ValueError, match="security_protected_parameter:api_url"):
        ParameterBundle(
            strategy_id="xs_alpha",
            config_version="v1",
            params={"execution": {"venue": {"api_url": "https://api.hyperliquid.xyz"}}},
        )
    with pytest.raises(ValueError, match="security_protected_parameter:HL_PRIVATE_KEY"):
        ParameterBundle(
            strategy_id="xs_alpha",
            config_version="v1",
            params={"legs": [{"HL_PRIVATE_KEY": "0xdeadbeef"}]},
        )


def test_parameter_bundle_rejects_non_finite_values_and_computes_deterministic_sha256() -> None:
    for bad_val in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError, match="non_finite_parameter:"):
            ParameterBundle(strategy_id="mm_as", config_version="v1", params={"gamma": bad_val})
        with pytest.raises(ValueError, match="non_finite_parameter:"):
            ParameterBundle(strategy_id="mm_as", config_version="v1", params={"nested": [1.0, bad_val]})

    raw_params: dict[str, Any] = {"b": 2.0, "a": 1, "nested": {"z": True, "y": "ok"}}
    b1 = ParameterBundle(
        strategy_id="xs_alpha",
        config_version="v1.0",
        params=raw_params,
        description="first",
        build_sha="d9a77f6",
    )
    b2 = ParameterBundle(
        strategy_id="xs_alpha",
        config_version="v1.1",
        params={"nested": {"y": "ok", "z": True}, "a": 1, "b": 2.0},
        description="different metadata, identical params",
        build_sha="fffffff",
    )
    expected_sha = hashlib.sha256(
        json.dumps({"strategy_id": "xs_alpha", "params": b1.params}, sort_keys=True, separators=(",", ":")).encode(
            "utf-8"
        )
    ).hexdigest()[:16]
    assert len(b1.config_sha256) == 16
    assert b1.config_sha256 == expected_sha
    assert b1.config_sha256 == b2.config_sha256

    # Mutating original input dict must not mutate ParameterBundle
    raw_params["a"] = 999
    assert b1.params["a"] == 1
    assert b1.config_sha256 == expected_sha

    # Round-trip serialization
    restored = ParameterBundle.from_dict(b1.to_dict())
    assert restored == b1


# --------------------------------------------------------------------------- 2. ParameterStore & Instant Rollback


def test_parameter_store_atomic_persistence_multi_rollback_and_build_sha_preservation(tmp_path: Path) -> None:
    store = ParameterStore(tmp_path)
    assert store.get_active("xs_alpha") is None
    assert store.list_history("xs_alpha") == []

    v1 = ParameterBundle(
        strategy_id="xs_alpha",
        config_version="v1.0",
        params={"z_thresh": 1.25, "max_w": 0.15},
        build_sha="d9a77f6",
    )
    v2 = ParameterBundle(
        strategy_id="xs_alpha",
        config_version="v1.1",
        params={"z_thresh": 1.50, "max_w": 0.15},
        build_sha="d9a77f6",
    )
    v3 = ParameterBundle(
        strategy_id="xs_alpha",
        config_version="v1.2",
        params={"z_thresh": 1.75, "max_w": 0.18},
        build_sha="d9a77f6",
    )
    other = ParameterBundle(
        strategy_id="mm_as",
        config_version="mm_v1",
        params={"gamma": 0.12},
        build_sha="d9a77f6",
    )

    store.set_active(v1, reason="bootstrap", now_ms=1_000)
    store.set_active(other, reason="bootstrap_mm", now_ms=1_500)
    store.set_active(v2, reason="tune_1", now_ms=2_000)
    store.set_active(v3, reason="tune_2", now_ms=3_000)

    # Files live at exact ADR-002 paths
    assert (tmp_path / "hl_shadow" / "params" / "active_params.json").is_file()
    assert (tmp_path / "hl_shadow" / "params" / "history.jsonl").is_file()

    # Fresh store instance reloads persisted state cleanly
    reloaded = ParameterStore(tmp_path)
    cur = reloaded.get_active("xs_alpha")
    assert cur is not None
    assert cur.config_version == "v1.2"
    assert cur.build_sha == "d9a77f6"
    assert reloaded.get_active("mm_as") is not None
    assert reloaded.get_active("mm_as").config_version == "mm_v1"  # type: ignore[union-attr]

    # Instant rollback v1.2 -> v1.1 without changing build_sha
    rb1 = reloaded.rollback("xs_alpha", reason="revert_v1_2", now_ms=4_000)
    assert rb1.config_version == "v1.1"
    assert rb1.config_sha256 == v2.config_sha256
    assert rb1.build_sha == "d9a77f6"
    assert reloaded.get_active("xs_alpha").config_version == "v1.1"  # type: ignore[union-attr]

    # Second rollback v1.1 -> v1.0 without changing build_sha
    rb2 = reloaded.rollback("xs_alpha", reason="revert_v1_1", now_ms=5_000)
    assert rb2.config_version == "v1.0"
    assert rb2.config_sha256 == v1.config_sha256
    assert rb2.build_sha == "d9a77f6"

    # Cannot rollback past initial version
    with pytest.raises(ValueError, match="No previous parameter version"):
        reloaded.rollback("xs_alpha", now_ms=6_000)

    # History contains all 5 events for xs_alpha and excludes mm_as
    hist = reloaded.list_history("xs_alpha")
    assert len(hist) == 5
    assert [h["event"] for h in hist] == ["set_active", "set_active", "set_active", "rollback", "rollback"]

    # Tampered active_params.json fails closed on read
    tampered = json.loads(store.active_path.read_text(encoding="utf-8"))
    tampered["strategies"]["xs_alpha"]["params"]["testnet_api_url"] = "https://api.hyperliquid.xyz"
    store.active_path.write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(ValueError, match="security_protected_parameter:testnet_api_url"):
        reloaded.get_active("xs_alpha")


# --------------------------------------------------------------------------- 3. Parallel ShadowRunner Isolation & L2 Realism


def test_shadow_runner_isolation_l2_queue_priority_and_registry_parity(tmp_path: Path) -> None:
    meta = _sample_meta()
    registry = _sample_registry()
    control = ParameterBundle(strategy_id="xs_alpha", config_version="v1.0", params={"w": 0.10}, build_sha="d9a77f6")
    cand_a = ParameterBundle(strategy_id="xs_alpha", config_version="v1.1", params={"w": 0.15}, build_sha="d9a77f6")
    cand_b = ParameterBundle(strategy_id="xs_alpha", config_version="v1.2", params={"w": 0.00}, build_sha="d9a77f6")

    def signal_fn(
        bundle: ParameterBundle,
        books: dict[str, L2TopBook],
        positions: dict[str, float],
        ts_ms: int,
    ) -> dict[str, float]:
        # Intentionally mutate input dicts to verify defensive copying prevents cross-variant leakage
        books.clear()
        positions["BTC"] = 999.0
        w = float(bundle.params["w"])
        if w <= 0.0:
            return {}
        return {"BTC": w, "ETH": -w, "WLFI": 0.05}

    runner = ShadowRunner(
        control_bundle=control,
        candidate_bundles=[cand_a, cand_b],
        signal_fn=signal_fn,
        meta=meta,
        initial_equity_usd=100_000.0,
        maker_fee_bps=1.5,
        taker_fee_bps=4.5,
        registry=registry,
        risk_limits=RiskLimits(max_child_usd=50_000.0),
    )

    assert runner.candidate_ids == ("v1.1", "v1.2")
    assert runner.get_adapter(CONTROL_VARIANT_ID) is not runner.get_adapter("v1.1")
    assert runner.get_adapter("v1.1") is not runner.get_adapter("v1.2")

    ts0 = 1_750_000_000_000
    books0 = _make_books(100_000.0, 2_500.0, ts0, bid_usd1=5_000.0, ask_usd1=5_000.0, include_wlfi=True)
    eq0 = runner.step(books0, trades_by_coin=None, ts_ms=ts0)
    assert set(eq0.keys()) == {"control", "v1.1", "v1.2"}
    # Resting ALO orders placed on tick 0; no trades yet -> 0 fills and WLFI blocked by registry!
    for vid in ("control", "v1.1"):
        ad = runner.get_adapter(vid)
        assert len(ad.fills) == 0
        resting_coins = {o.coin for o in ad.resting_orders.values()}
        assert resting_coins == {"BTC", "ETH"}
        assert "WLFI" not in resting_coins
    assert len(runner.get_adapter("v1.2").resting_orders) == 0

    # Tick 1: small trade print ($3,000) does NOT clear queue_ahead_usd ($5,000) -> 0 fills!
    ts1 = ts0 + 3_600_000
    books1 = _make_books(100_000.0, 2_500.0, ts1, bid_usd1=5_000.0, ask_usd1=5_000.0, include_wlfi=True)
    small_trades = {
        "BTC": [{"px": books0["BTC"].best_bid, "sz": 0.03, "side": "A", "time": ts1}],  # ~$3,000 < $5,000 queue
        "ETH": [{"px": books0["ETH"].best_ask, "sz": 1.0, "side": "B", "time": ts1}],  # ~$2,500 < $5,000 queue
    }
    runner.step(books1, trades_by_coin=small_trades, ts_ms=ts1)
    assert runner.get_metrics("control").fills_count == 0
    assert runner.get_metrics("v1.1").fills_count == 0

    # Tick 2: trade print clears queue + fills resting orders; BTC rallies +2%, ETH drops -2%!
    ts2 = ts1 + 3_600_000
    books2 = _make_books(102_000.0, 2_450.0, ts2, bid_usd1=1_000.0, ask_usd1=1_000.0, include_wlfi=True)
    runner.step(books2, trades_by_coin=_crossing_trades_for_books(books1, ts2), ts_ms=ts2)

    m_ctrl = runner.get_metrics("control")
    m_a = runner.get_metrics("v1.1")
    m_b = runner.get_metrics("v1.2")

    assert m_ctrl.fills_count > 0 and m_a.fills_count > 0
    assert m_b.fills_count == 0 and m_b.equity_usd == pytest.approx(100_000.0)
    # Candidate v1.1 (15% long BTC / 15% short ETH) outperformed control (10%) on BTC rally + ETH drop
    assert m_a.equity_usd > m_ctrl.equity_usd > 100_000.0
    assert m_ctrl.clean_hours == pytest.approx(2.0)
    assert m_a.total_fees_usd > 0.0 and m_a.total_turnover_usd > m_ctrl.total_turnover_usd

    ctrl_rets, cand_rets = runner.get_paired_returns("v1.1")
    assert len(ctrl_rets) == 2 and len(cand_rets) == 2
    assert cand_rets[-1] > ctrl_rets[-1]

    # Atomic read-only report export
    report_path = tmp_path / "shadow_report.json"
    report = runner.export_report_json(report_path)
    assert report_path.is_file()
    loaded = json.loads(report_path.read_text(encoding="utf-8"))
    assert loaded["build_sha"] == "d9a77f6"
    assert loaded["ticks"] == 3
    assert set(loaded["variants"].keys()) == {"control", "v1.1", "v1.2"}
    assert loaded["comparisons"]["v1.1"]["net_return_delta_pct"] > 0.0
    assert report["comparisons"]["v1.1"]["paired_samples"] == 2

    # Monotonic timestamp guard
    with pytest.raises(ValueError, match="non-decreasing"):
        runner.step(books2, ts_ms=ts1)


def test_shadow_runner_constructor_validation_and_id_disambiguation() -> None:
    meta = _sample_meta()
    ctrl = ParameterBundle(strategy_id="xs_alpha", config_version="control", params={"k": 1})
    cand1 = ParameterBundle(strategy_id="xs_alpha", config_version="control", params={"k": 2})
    cand2 = ParameterBundle(strategy_id="xs_alpha", config_version="control", params={"k": 3})

    with pytest.raises(ValueError, match="at least one"):
        ShadowRunner(control_bundle=ctrl, candidate_bundles=[], signal_fn=lambda b, bk, p, t: {}, meta=meta)

    wrong_strat = ParameterBundle(strategy_id="other_strat", config_version="v2", params={"k": 2})
    with pytest.raises(ValueError, match="does not match control"):
        ShadowRunner(control_bundle=ctrl, candidate_bundles=[wrong_strat], signal_fn=lambda b, bk, p, t: {}, meta=meta)

    runner = ShadowRunner(
        control_bundle=ctrl,
        candidate_bundles=[cand1, cand2],
        signal_fn=lambda b, bk, p, t: {},
        meta=meta,
    )
    assert len(runner.candidate_ids) == 2
    assert CONTROL_VARIANT_ID not in runner.candidate_ids
    assert len(set(runner.variant_ids)) == 3


# --------------------------------------------------------------------------- 4. ForwardJudgePromoter Gates & Atomic Promotion


def _run_oscillating_shadow_session(
    *,
    hours: int,
    cand_mode: str,
    critical_breach_at_step: int | None = None,
) -> ShadowRunner:
    """Drive a realistic oscillating L2 session where candidate and control execute round-trip trades.

    ``cand_mode``:
    - ``"superior"``: candidate captures every swing with clean timing (+return, +Sharpe, low DD).
    - ``"underperform"``: candidate trades opposite to alpha (loses money vs control).
    - ``"high_dd"``: candidate takes an oversized wrong-way hit causing > max DD degradation.
    - ``"marginal"``: candidate slightly improves on control but stays below statistical thresholds.
    """
    meta = _sample_meta()
    control = ParameterBundle(
        strategy_id="xs_alpha",
        config_version="v1.0",
        params={"mode": "control"},
        build_sha="d9a77f6",
    )
    candidate = ParameterBundle(
        strategy_id="xs_alpha",
        config_version="v2.0",
        params={"mode": cand_mode},
        build_sha="other_sha_ignored_on_promote",
    )

    # Deterministic 4-hour oscillation cycle:
    # phase 0: enter position (fills at phase 1)
    # phase 1: BTC moves +1.2% (favorable for long BTC / short ETH) -> hold
    # phase 2: BTC moves +1.8% -> exit to 0 (fills at phase 3 -> closed trade!)
    # phase 3: flat, reset baseline price for next cycle
    base_ts = 1_750_000_000_000

    def signal_fn(
        bundle: ParameterBundle,
        books: dict[str, L2TopBook],
        positions: dict[str, float],
        ts_ms: int,
    ) -> dict[str, float]:
        step_idx = (ts_ms - base_ts) // 3_600_000
        phase = step_idx % 4
        cycle = step_idx // 4
        mode = str(bundle.params["mode"])

        if phase in (0, 1):
            if mode == "control":
                # Control enters small weight and misses every 2nd cycle
                w = 0.05 if (cycle % 2 == 0) else -0.02
                return {"BTC": w, "ETH": -w}
            if mode == "superior":
                # Candidate consistently captures the swing with clean sizing
                return {"BTC": 0.16, "ETH": -0.16}
            if mode == "underperform":
                return {"BTC": -0.12, "ETH": 0.12}
            if mode == "high_dd":
                return {"BTC": -0.22, "ETH": 0.22}
            if mode == "marginal":
                # Nearly identical to control -> tiny positive edge, low t-stat
                w = 0.055 if (cycle % 2 == 0) else -0.018
                return {"BTC": w, "ETH": -w}
        # Phase 2 & 3: close positions back to flat so each 4h cycle completes closed round-trip trades
        return {"BTC": 0.0, "ETH": 0.0}

    runner = ShadowRunner(
        control_bundle=control,
        candidate_bundles=[candidate],
        signal_fn=signal_fn,
        meta=meta,
        initial_equity_usd=100_000.0,
        maker_fee_bps=1.0,
        taker_fee_bps=4.5,
        risk_limits=RiskLimits(max_child_usd=50_000.0, max_drawdown_pct=25.0),
    )

    prev_books: dict[str, L2TopBook] | None = None
    for h in range(hours + 1):
        ts_ms = base_ts + h * 3_600_000
        phase = h % 4
        cycle = h // 4
        # Deterministic slight jitter across cycles so paired return variance is realistic (non-zero)
        jitter = 1.0 + 0.0015 * ((cycle % 5) - 2)
        if phase == 0:
            btc_mid = 100_000.0 * jitter
            eth_mid = 2_500.0 * jitter
        elif phase == 1:
            btc_mid = 100_100.0 * jitter
            eth_mid = 2_498.0 * jitter
        elif phase == 2:
            btc_mid = 101_400.0 * jitter
            eth_mid = 2_465.0 * jitter
        else:
            btc_mid = 101_500.0 * jitter
            eth_mid = 2_462.0 * jitter

        books = _make_books(btc_mid, eth_mid, ts_ms)
        trades = _crossing_trades_for_books(prev_books, ts_ms) if prev_books is not None else None
        breaches = {"v2.0": 1} if (critical_breach_at_step is not None and h == critical_breach_at_step) else None
        runner.step(books, trades_by_coin=trades, ts_ms=ts_ms, critical_breaches_by_variant=breaches)
        prev_books = books

    return runner


def test_forward_judge_promoter_promotes_superior_candidate_and_preserves_build_sha(tmp_path: Path) -> None:
    runner = _run_oscillating_shadow_session(hours=80, cand_mode="superior")
    promoter = ForwardJudgePromoter()
    policy = PromotionPolicy(
        min_clean_hours=72.0,
        min_closed_trades=10,
        min_sharpe_delta=0.15,
        min_paired_tstat=1.50,
        max_dd_degradation_pct=0.50,
        require_zero_critical_breaches=True,
    )

    decision = promoter.evaluate(runner, "v2.0", policy=policy, now_ms=9_999_999)
    assert decision.verdict == "PROMOTE"
    assert decision.approved is True
    assert decision.reasons == ("all_gates_passed",)
    assert decision.clean_hours >= 72.0
    assert decision.closed_trades_count >= 10
    assert decision.sharpe_delta >= 0.15
    assert decision.paired_tstat >= 1.50
    assert decision.net_return_delta_pct > 0.0
    assert decision.max_dd_delta_pct <= 0.50

    # Dry-run MUST NOT modify ParameterStore
    store = ParameterStore(tmp_path)
    store.set_active(runner.control_bundle, reason="prod_init", now_ms=1_000)
    dry_decision = promoter.promote_if_approved(
        runner, "v2.0", store, policy=policy, dry_run=True, now_ms=9_999_999
    )
    assert dry_decision.approved is True
    assert store.get_active("xs_alpha").config_version == "v1.0"  # type: ignore[union-attr]

    # Real promotion atomically updates store, preserves build_sha, and allows instant rollback!
    live_decision = promoter.promote_if_approved(
        runner, "v2.0", store, policy=policy, dry_run=False, now_ms=9_999_999
    )
    assert live_decision.approved is True
    active = store.get_active("xs_alpha")
    assert active is not None
    assert active.config_version == "v2.0"
    assert active.config_sha256 == runner.get_bundle("v2.0").config_sha256
    assert active.build_sha == "d9a77f6"  # build_sha preserved — never reset!

    rolled = store.rollback("xs_alpha", reason="operator_revert", now_ms=10_000_000)
    assert rolled.config_version == "v1.0"
    assert rolled.build_sha == "d9a77f6"


def test_forward_judge_promoter_hold_and_reject_gates(tmp_path: Path) -> None:
    promoter = ForwardJudgePromoter()
    policy = PromotionPolicy(
        min_clean_hours=72.0,
        min_closed_trades=10,
        min_sharpe_delta=0.15,
        min_paired_tstat=1.50,
        max_dd_degradation_pct=0.50,
        require_zero_critical_breaches=True,
    )

    # 1. HOLD on insufficient clean_hours (even though superior)
    runner_short = _run_oscillating_shadow_session(hours=24, cand_mode="superior")
    d_short = promoter.evaluate(runner_short, "v2.0", policy=policy)
    assert d_short.verdict == "HOLD" and d_short.approved is False
    assert any(r.startswith("insufficient_clean_hours:") for r in d_short.reasons)

    # 2. HOLD on insufficient closed_trades when clean_hours passes
    d_trades = promoter.evaluate(
        runner_short,
        "v2.0",
        policy=PromotionPolicy(min_clean_hours=12.0, min_closed_trades=100),
    )
    assert d_trades.verdict == "HOLD" and d_trades.approved is False
    assert any(r.startswith("insufficient_closed_trades:") for r in d_trades.reasons)

    # 3. Immediate REJECT on critical_invariant_breaches > 0 (even during warm-up!)
    runner_breach = _run_oscillating_shadow_session(hours=12, cand_mode="superior", critical_breach_at_step=3)
    d_breach = promoter.evaluate(runner_breach, "v2.0", policy=policy)
    assert d_breach.verdict == "REJECT" and d_breach.approved is False
    assert any(r.startswith("critical_invariant_breaches:") for r in d_breach.reasons)

    # 4. Immediate REJECT on max DD degradation (even during warm-up!)
    runner_dd = _run_oscillating_shadow_session(hours=24, cand_mode="high_dd")
    d_dd = promoter.evaluate(runner_dd, "v2.0", policy=policy)
    assert d_dd.verdict == "REJECT" and d_dd.approved is False
    assert any(r.startswith("max_dd_degradation:") for r in d_dd.reasons)

    # 5. REJECT on full-sample underperformance (even with generous DD cap)
    runner_under = _run_oscillating_shadow_session(hours=80, cand_mode="underperform")
    d_under = promoter.evaluate(
        runner_under,
        "v2.0",
        policy=PromotionPolicy(
            min_clean_hours=72.0,
            min_closed_trades=10,
            max_dd_degradation_pct=50.0,
        ),
    )
    assert d_under.verdict == "REJECT" and d_under.approved is False
    assert any(r.startswith("underperforms_") for r in d_under.reasons)

    # 6. promote_if_approved does NOT mutate store when rejected
    store = ParameterStore(tmp_path)
    store.set_active(runner_under.control_bundle, reason="init", now_ms=1_000)
    res = promoter.promote_if_approved(
        runner_under,
        "v2.0",
        store,
        policy=PromotionPolicy(min_clean_hours=72.0, min_closed_trades=10, max_dd_degradation_pct=50.0),
    )
    assert res.approved is False
    assert store.get_active("xs_alpha").config_version == "v1.0"  # type: ignore[union-attr]


def test_paired_tstat_zero_variance_and_small_sample_edge_cases() -> None:
    # < 2 observations -> 0.0
    assert _compute_paired_tstat([], []) == 0.0
    assert _compute_paired_tstat([0.01], [0.02]) == 0.0

    # Identical series -> zero mean, zero variance -> 0.0
    assert _compute_paired_tstat([0.01, -0.01, 0.02], [0.01, -0.01, 0.02]) == 0.0

    # Strictly constant positive diff -> large finite positive t-stat (JSON-safe)
    t_pos = _compute_paired_tstat([0.0, 0.0, 0.0, 0.0], [0.001, 0.001, 0.001, 0.001])
    assert math.isfinite(t_pos) and t_pos > 10.0

    # Strictly constant negative diff -> large finite negative t-stat (JSON-safe)
    t_neg = _compute_paired_tstat([0.001, 0.001, 0.001, 0.001], [0.0, 0.0, 0.0, 0.0])
    assert math.isfinite(t_neg) and t_neg < -10.0

    # Standard paired t-stat exact formula check
    ctrl = [0.0, 0.0, 0.0, 0.0]
    cand = [0.01, 0.02, 0.03, 0.02]
    # d = [0.01, 0.02, 0.03, 0.02], mean=0.02, ddof=1 std=sqrt(0.0002/3), se=std/2
    expected = 0.02 / (math.sqrt(0.0002 / 3.0) / 2.0)
    assert _compute_paired_tstat(ctrl, cand) == pytest.approx(expected, rel=1e-9)


def test_marginal_hold_empty_store_seed_non_finite_breach_and_sliced_closed_trade_count(tmp_path: Path) -> None:
    promoter = ForwardJudgePromoter()

    # 1. Marginal positive candidate on full sample -> HOLD (below statistical significance gate)
    runner_marg = _run_oscillating_shadow_session(hours=80, cand_mode="marginal")
    d_marg = promoter.evaluate(
        runner_marg,
        "v2.0",
        policy=PromotionPolicy(
            min_clean_hours=72.0,
            min_closed_trades=10,
            min_sharpe_delta=50.0,  # unreachably high Sharpe delta gate
            min_paired_tstat=50.0,  # unreachably high t-stat gate
            max_dd_degradation_pct=5.0,
        ),
    )
    assert d_marg.verdict == "HOLD" and d_marg.approved is False
    assert d_marg.net_return_delta_pct > 0.0
    assert any(r.startswith("insufficient_sharpe_delta:") for r in d_marg.reasons)
    assert any(r.startswith("insufficient_paired_tstat:") for r in d_marg.reasons)
    # Strict JSON serialization check on PromotionDecision.to_dict()
    assert json.loads(json.dumps(d_marg.to_dict(), allow_nan=False))["verdict"] == "HOLD"

    # 2. Promoting into an empty ParameterStore auto-seeds control for instant rollback
    runner_sup = _run_oscillating_shadow_session(hours=80, cand_mode="superior")
    empty_store = ParameterStore(tmp_path / "empty_store")
    d_prom = promoter.promote_if_approved(
        runner_sup,
        "v2.0",
        empty_store,
        policy=PromotionPolicy(min_clean_hours=72.0, min_closed_trades=10),
        now_ms=123_456,
    )
    assert d_prom.approved is True
    assert empty_store.get_active("xs_alpha").config_version == "v2.0"  # type: ignore[union-attr]
    assert empty_store.get_active("xs_alpha").build_sha == "d9a77f6"  # type: ignore[union-attr]
    rb = empty_store.rollback("xs_alpha", now_ms=123_500)
    assert rb.config_version == "v1.0" and rb.build_sha == "d9a77f6"

    # 3. Non-finite signal weight triggers critical breach ONLY for the offending variant,
    #    and multi-slice close counts as 1 closed trade (not N child slices).
    meta = _sample_meta()
    ctrl = ParameterBundle(strategy_id="xs_alpha", config_version="v1.0", params={"role": "ctrl"})
    cand_bad = ParameterBundle(strategy_id="xs_alpha", config_version="v_nan", params={"role": "nan"})
    step_counter = {"n": 0}

    def sig(b: ParameterBundle, books: dict[str, L2TopBook], pos: dict[str, float], ts_ms: int) -> dict[str, float]:
        if b.params["role"] == "nan":
            return {"BTC": float("nan")}
        # Step 0: open $5,000 BTC (5 slices of $1,000); Step 1: close back to 0 (5 slices of $1,000)
        return {"BTC": 0.05} if step_counter["n"] == 0 else {"BTC": 0.0}

    runner_iso = ShadowRunner(
        control_bundle=ctrl,
        candidate_bundles=[cand_bad],
        signal_fn=sig,
        meta=meta,
        initial_equity_usd=100_000.0,
        risk_limits=RiskLimits(max_child_usd=1_000.0),
    )
    ts0 = 1_750_000_000_000
    b0 = _make_books(100_000.0, 2_500.0, ts0)
    runner_iso.step(b0, ts_ms=ts0)
    step_counter["n"] = 1
    b1 = _make_books(100_100.0, 2_500.0, ts0 + 3_600_000)
    runner_iso.step(b1, trades_by_coin=_crossing_trades_for_books(b0, ts0 + 3_600_000), ts_ms=ts0 + 3_600_000)
    step_counter["n"] = 2
    b2 = _make_books(100_200.0, 2_500.0, ts0 + 7_200_000)
    runner_iso.step(b2, trades_by_coin=_crossing_trades_for_books(b1, ts0 + 7_200_000), ts_ms=ts0 + 7_200_000)

    m_ctrl = runner_iso.get_metrics("control")
    m_nan = runner_iso.get_metrics("v_nan")
    assert m_ctrl.critical_invariant_breaches == 0
    assert m_nan.critical_invariant_breaches >= 1
    # Multi-slice open (5 fills) + multi-slice close (5 fills) = >= 10 fills, but exactly 1 closed trade!
    assert m_ctrl.fills_count >= 10
    assert m_ctrl.closed_trades_count == 1

    # get_paired_returns rejects 'control' and unknown ids
    with pytest.raises(ValueError, match="candidate"):
        runner_iso.get_paired_returns("control")
    with pytest.raises(KeyError):
        runner_iso.get_paired_returns("does_not_exist")

