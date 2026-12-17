"""Black-box acceptance & regression tests for R3 Domain D (D-A1..D-A10)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pandas as pd
import pytest

from hl_quant import hl_autopilot as ap
from hl_quant import hl_listing_short_paper as ls
from hl_quant.apps import inprocess_worker as ipw
from hl_quant.scheduler import WorkerScheduler


def _make_sleeves(
    *,
    sa_z: list[float] | None = None,
    ma_last_tick_ms: int | None = None,
    cex_eq: float = 100_000.0,
) -> dict[str, dict[str, Any]]:
    return {
        "cex_dex_paper": {
            "active": True,
            "positions_count": 3,
            "deployed_frac": 0.9,
            "equity_usd": cex_eq,
            "starting_capital_usd": 100_000.0,
            "trailing_dd_pct": 0.0,
            "expected_apr_pct": 18.0,
            "returns": [0.001, 0.0005] * 12,
            "returns_dt_hours": [4.0] * 24,
        },
        "xs_funding_vr_paper": {
            "active": True,
            "positions_count": 4,
            "deployed_frac": 0.85,
            "equity_usd": 50_000.0,
            "starting_capital_usd": 50_000.0,
            "trailing_dd_pct": 0.0,
            "expected_apr_pct": 14.0,
            "returns": [0.0008, 0.0004] * 12,
            "returns_dt_hours": [4.0] * 24,
        },
        "stat_arb_paper": {
            "active": True,
            "positions_count": 1,
            "deployed_frac": 0.5,
            "equity_usd": 100_000.0,
            "starting_capital_usd": 100_000.0,
            "trailing_dd_pct": 0.5,
            "expected_apr_pct": 10.0,
            "standardized_returns": sa_z if sa_z is not None else [0.2, 0.3] * 10,
            "returns": [0.0002, 0.0001] * 12,
            "returns_dt_hours": [4.0] * 24,
        },
        "micro_alpha_paper": {
            "active": True,
            "positions_count": 0,
            "deployed_frac": 0.0,
            "equity_usd": 25_000.0,
            "starting_capital_usd": 25_000.0,
            "trailing_dd_pct": 0.0,
            "expected_apr_pct": 12.0,
            "last_tick_ms": ma_last_tick_ms or 0,
            "returns": [0.0005, 0.0002] * 12,
            "returns_dt_hours": [4.0] * 24,
        },
        "tier0_lending_reserve": {"active": True, "apr_pct": 5.0},
        "hlp_savings_reserve": {"active": True, "apr_pct": 12.0},
    }


def test_d_a1_post_ewma_hard_caps_preserves_healthy_floors_and_cusum_caps() -> None:
    """D-A1: _enforce_post_ewma_hard_caps preserves healthy floors & CUSUM caps, deducting rounding only from headroom."""
    cfg = ap.AutopilotConfig(
        min_healthy_cex_dex_weight=0.24,
        min_xs_funding_vr_weight=0.12,
        min_tier0_reserve_weight=0.10,
        max_hlp_reserve_weight=0.10,
        max_single_sleeve_weight=0.40,
        enable_cusum_alpha_brake=True,
    )
    sleeves = _make_sleeves()
    # Suppose post-EWMA weights had cex_dex below floor (0.18 < 0.24), xs_funding_vr below floor (0.08 < 0.12),
    # stat_arb_paper CUSUM-capped (scale=0.0 -> cap 0.0), and excess tier0_lending_reserve.
    raw_w = {
        "cex_dex_paper": 0.18,
        "xs_funding_vr_paper": 0.08,
        "stat_arb_paper": 0.19,
        "tier0_lending_reserve": 0.45,
        "hlp_savings_reserve": 0.10,
    }
    floors = {"cex_dex_paper": 0.24, "xs_funding_vr_paper": 0.12}
    cusum_scales = {"stat_arb_paper": 0.0}

    out = ap._enforce_post_ewma_hard_caps(
        raw_w,
        sleeves,
        cfg=cfg,
        internal_hlp_share=0.0,
        floors=floors,
        cusum_budget_scales=cusum_scales,
    )
    assert out["cex_dex_paper"] >= 0.24 - 1e-4
    assert out["xs_funding_vr_paper"] >= 0.12 - 1e-4
    assert out["stat_arb_paper"] == pytest.approx(0.0, abs=1e-6)
    assert sum(out.values()) == pytest.approx(1.0, abs=1e-4)


@pytest.mark.parametrize("scoped_remediation", [False, True])
def test_d_a2_cusum_quarantine_breach_unwinds_despite_payback_hurdle_and_ewma(
    tmp_path: Path, scoped_remediation: bool
) -> None:
    """D-A2: cusum_quarantine_breach bypasses payback_hurdle_failed & EWMA pull-up, unwinding quarantined bleeder."""
    t0 = 1_700_000_000_000
    t1 = t0 + 3_600_000  # 1h (< 72h min_rebalance_interval_hours)
    data_root = tmp_path / f"paper_{scoped_remediation}"
    data_root.mkdir(parents=True, exist_ok=True)

    # Seed healthy sleeves + severely declining stat_arb_paper ticks.parquet so CUSUM triggers quarantine
    (data_root / "hl_stat_arb_paper").mkdir(parents=True)
    (data_root / "hl_stat_arb_paper" / "state.json").write_text(
        json.dumps(
            {
                "equity_usd": 97_600.0,
                "starting_capital_usd": 100_000.0,
                "free_cash_usd": 50_000.0,
                "positions": {"BTC/BNB": {"notional_a_usd": 10_000.0}},
                "trailing_dd_pct": 1.0,  # below sleeve_dd_stop_pct=4.0, so ONLY CUSUM quarantine triggers!
            }
        ),
        encoding="utf-8",
    )
    sa_rows = [{"ts_ms": t0 - (24 - i) * 3_600_000, "equity_usd": 100_000.0 - i * 100.0} for i in range(25)]
    pd.DataFrame(sa_rows).to_parquet(data_root / "hl_stat_arb_paper" / "ticks.parquet", index=False)
    (data_root / "hl_cex_dex_paper").mkdir(parents=True)
    (data_root / "hl_cex_dex_paper" / "state.json").write_text(
        json.dumps(
            {
                "equity_usd": 100_000.0,
                "starting_capital_usd": 100_000.0,
                "free_cash_usd": 10_000.0,
                "positions": {"ETH": {}},
                "expected_apr_pct": 12.0,
                "trailing_dd_pct": 0.0,
            }
        ),
        encoding="utf-8",
    )

    # Pre-seed autopilot state holding stat_arb_paper at 20% while cooldown/payback hurdle would normally block rebalance
    ap_dir = data_root / "hl_autopilot"
    ap_dir.mkdir(parents=True)
    seed_ap = {
        "starting_capital_usd": 250_000.0,
        "equity_usd": 250_000.0,
        "gross_equity_usd": 250_000.0,
        "net_equity_usd": 250_000.0,
        "last_tick_ms": t0,
        "last_rebalance_ms": t0,  # only 1h ago -> cooldown active
        "rebalances_count": 1,
        "actual_weights": {
            "stat_arb_paper": 0.20,
            "cex_dex_paper": 0.50,
            "tier0_lending_reserve": 0.30,
        },
        "target_weights": {
            "stat_arb_paper": 0.20,  # high prev_target must NOT pull CUSUM-quarantined sleeve back up via EWMA!
            "cex_dex_paper": 0.50,
            "tier0_lending_reserve": 0.30,
        },
        "sleeve_allocations_usd": {
            "stat_arb_paper": 50_000.0,
            "cex_dex_paper": 125_000.0,
            "tier0_lending_reserve": 75_000.0,
        },
    }
    (ap_dir / "state.json").write_text(json.dumps(seed_ap), encoding="utf-8")

    cfg = ap.AutopilotConfig(
        enable_cusum_alpha_brake=True,
        enable_scoped_cap_remediation=scoped_remediation,
        min_rebalance_interval_hours=72.0,
        max_rebalance_payback_days=1.0,  # strict payback hurdle
        min_rebalance_gain_to_cost_ratio=10.0,
        target_weight_ewma_alpha=0.20,
        min_healthy_cex_dex_weight=0.24,
        enable_go_live_gate_scaling=False,
    )
    res = ap.run_autopilot_tick(
        data_root=data_root,
        cfg=cfg,
        now_ms=t1,
        daily_closes={"BTC": [100.0 + i * 0.1 for i in range(45)]},
    )
    st = res["state"]
    assert st["target_weights"]["stat_arb_paper"] <= 0.04 + 1e-4
    assert st["actual_weights"]["stat_arb_paper"] <= st["target_weights"]["stat_arb_paper"] + 0.005
    assert st["rebalances_count"] >= 2
    rb_df = pd.read_parquet(data_root / "hl_autopilot" / "rebalances.parquet")
    assert not rb_df.empty
    assert str(rb_df.iloc[-1]["reason"]) == "hard_limit_breach"
    cusum_diag = (st.get("risk_telemetry") or {}).get("cusum_decay_brake") or {}
    assert "stat_arb_paper" in (cusum_diag.get("quarantined_sleeves") or [])


def test_d_a4_cta_state_gross_and_net_zeroed_when_final_cta_usd_is_zero(tmp_path: Path) -> None:
    """D-A4: cta_state['gross_leverage'] == 0.0 and net_exposure == 0.0 when final_cta_usd <= 0."""
    t0 = 1_700_000_000_000
    data_root = tmp_path / "paper_cta"
    (data_root / "hl_cex_dex_paper").mkdir(parents=True)
    (data_root / "hl_cex_dex_paper" / "state.json").write_text(
        json.dumps({"equity_usd": 100_000.0, "starting_capital_usd": 100_000.0, "positions": {"ETH": {}}}),
        encoding="utf-8",
    )
    # Uptrend -> crisis CTA is flat, OR max_directional_weight=0.0 -> final_cta_usd = 0.0
    # Even if daily_closes are strongly down (so cta_snap has nonzero theoretical weights), max_directional_weight=0.0 forces final_cta_usd=0.0!
    down_closes = [100.0 * (0.985 ** i) for i in range(45)]
    res = ap.run_autopilot_tick(
        data_root=data_root,
        cfg=ap.AutopilotConfig(max_directional_weight=0.0),
        now_ms=t0,
        daily_closes={"BTC": down_closes},
    )
    cta_st = res["state"]["cta_state"]
    assert cta_st["gross_leverage"] == pytest.approx(0.0)
    assert cta_st["net_exposure"] == pytest.approx(0.0)


def test_d_a10_scheduler_deps_listing_short_retry_and_bus_health_probe_resilience(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """D-A10: autopilot_allocator dependencies include xs_meta_combiner/boros_paper/frontier_persistence; _info retries TransportError; bus_health_probe survives transient JSON parse race."""
    deps, _wait = WorkerScheduler.DEFAULT_JOB_DEPENDENCIES["autopilot_allocator"]
    for req_job in ("xs_meta_combiner", "boros_paper", "frontier_persistence"):
        assert req_job in deps

    # hl_listing_short_paper._info retries transient TransportError
    attempts = {"n": 0}

    def _handler(request: httpx.Request) -> httpx.Response:
        attempts["n"] += 1
        if attempts["n"] < 3:
            raise httpx.ConnectError("transient", request=request)
        return httpx.Response(200, json={"ok": True})

    monkeypatch.setattr(ls.time, "sleep", lambda _s: None)
    with httpx.Client(transport=httpx.MockTransport(_handler)) as client:
        out = ls._info(client, {"type": "metaAndAssetCtxs"}, "https://api.hyperliquid.xyz/info")
    assert out == {"ok": True}
    assert attempts["n"] == 3

    # bus_health_probe survives a single transient JSON parse / stale read race
    bus_dir = tmp_path / "data"
    snap_path = ipw.default_market_snapshot_path(bus_dir)
    snap_path.parent.mkdir(parents=True, exist_ok=True)
    snap_path.write_text('{"ts_ms": 0}', encoding="utf-8")

    real_loader = ipw.load_fresh_bus_snapshot
    calls = {"n": 0}

    def _flaky_loader(d: Path, *, max_age_s: float = 30.0, now_ms: int | None = None) -> dict[str, Any] | None:
        calls["n"] += 1
        if calls["n"] == 1:
            return None  # simulate transient parse race on first read
        return {
            "ts_ms": int(now_ms or 0),
            "seq": 42,
            "ws_connected": True,
            "books_by_coin": {"BTC": {}},
        }

    _ = real_loader
    monkeypatch.setattr(ipw, "load_fresh_bus_snapshot", _flaky_loader)
    monkeypatch.setattr(ipw.time, "sleep", lambda _s: None)
    probe = ipw.bus_health_probe(bus_dir, max_age_s=30.0)
    assert probe["ok"] is True
    assert probe["fresh"] is True
    assert probe["seq"] == 42
    assert calls["n"] == 2
