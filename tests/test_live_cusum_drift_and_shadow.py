"""Tests for live CUSUM from ticks.parquet, opt-in Autopilot CUSUM brake,
promotion_gate unit-gross drift normalization, and auto-populated live ShadowRunner candidates.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
import yaml

from hl_quant import hl_autopilot as ap
from hl_quant.market_data_bus import (
    MarketDataBus,
    SharedMarketSnapshotStore,
    default_market_snapshot_path,
)


ROOT = Path(__file__).resolve().parents[1]


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def _write_bleeding_ticks_parquet(
    path: Path,
    *,
    start_equity: float = 50_000.0,
    total_drop_frac: float = 0.034,
    n_ticks: int = 16,
    base_ts_ms: int = 1_796_600_000_000,
    use_share_price_net: bool = False,
) -> None:
    """Write a realistic declining hourly ``ticks.parquet`` (~-3.4% drawdown over ``n_ticks``)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    # Mildly noisy steady bleed (similar to live hl_xsec_alpha_paper -$1,700 drop)
    step_drop = total_drop_frac / max(1, n_ticks - 1)
    jitter = [0.0, -0.0008, 0.0004, -0.0005, -0.0009, -0.0006, 0.0003, -0.0007]
    rows: list[dict[str, Any]] = []
    eq = float(start_equity)
    for i in range(n_ticks):
        if i > 0:
            r = -step_drop + jitter[i % len(jitter)] * 0.5
            eq = eq * (1.0 + r)
        row: dict[str, Any] = {
            "ts_ms": base_ts_ms + i * 3_600_000,
            "equity_usd": round(eq, 4),
        }
        if use_share_price_net:
            row["share_price_net"] = round(eq / start_equity, 6)
        rows.append(row)
    pd.DataFrame(rows).to_parquet(path, index=False)


def _write_flat_carry_ticks_parquet(
    path: Path,
    *,
    start_equity: float = 100_000.0,
    n_ticks: int = 24,
    base_ts_ms: int = 1_796_600_000_000,
) -> None:
    """Write flat positive carry ticks (~+0.0002% per tick) to test vol_floor protection."""
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = [
        {
            "tick_ms": base_ts_ms + i * 900_000,
            "equity_usd": round(start_equity + i * 0.2, 4),
        }
        for i in range(n_ticks)
    ]
    pd.DataFrame(rows).to_parquet(path, index=False)


def _publish_snapshot(data_root: Path, *, ts_ms: int) -> None:
    store = SharedMarketSnapshotStore(default_market_snapshot_path(data_root))
    bus = MarketDataBus(snapshot_store=store, max_stale_ms=10_000)
    bus.ws_connected = True
    for coin, bid, ask in (
        ("BTC", 95_000.0, 95_010.0),
        ("ETH", 3_200.0, 3_200.6),
        ("SOL", 180.0, 180.05),
        ("BNB", 650.0, 650.2),
    ):
        bus.ingest_ws_message(
            {
                "channel": "l2Book",
                "data": {
                    "coin": coin,
                    "time": ts_ms,
                    "levels": [
                        [{"px": str(bid), "sz": "50.0"}, {"px": str(bid * 0.999), "sz": "200.0"}],
                        [{"px": str(ask), "sz": "50.0"}, {"px": str(ask * 1.001), "sz": "200.0"}],
                    ],
                },
            },
            now_ms=ts_ms,
        )
    assert bus.flush_to_store(now_ms=ts_ms) is not None


# =========================================================================== 1. Live CUSUM from ticks.parquet


# =========================================================================== 2. Opt-in Autopilot CUSUM Brake


def test_hl_autopilot_opt_in_cusum_brake_scales_bleeding_sleeve_and_preserves_default_false(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("HL_AP_ENABLE_CUSUM_BRAKE", raising=False)
    monkeypatch.delenv("HL_AP_ENABLE_DYNAMIC_IDLE_FLOOR_RELEASE", raising=False)

    data_root = tmp_path / "paper"
    now_ms = 1_796_700_000_000

    # Healthy carry sleeve + bleeding XS sleeve (with real declining ticks.parquet)
    _write_json(
        data_root / "hl_spot_perp_paper" / "state.json",
        {
            "equity_usd": 100_500.0,
            "starting_capital_usd": 100_000.0,
            "locked_capital_usd": 70_000.0,
            "positions": {
                "ETH": {"base_symbol": "ETH", "direction": "forward", "perp_notional_usd": 40_000.0, "funding_apr_pct": 14.0}
            },
        },
    )
    _write_flat_carry_ticks_parquet(data_root / "hl_spot_perp_paper" / "ticks.parquet")

    _write_json(
        data_root / "hl_xsec_alpha_paper" / "state.json",
        {
            "equity_usd": 48_300.0,
            "starting_capital_usd": 50_000.0,
            "locked_capital_usd": 30_000.0,
            "positions": {
                "ETH": {"coin": "ETH", "signed_notional_usd": 15_000.0},
                "SOL": {"coin": "SOL", "signed_notional_usd": -15_000.0},
            },
        },
    )
    _write_bleeding_ticks_parquet(
        data_root / "hl_xsec_alpha_paper" / "ticks.parquet",
        start_equity=50_000.0,
        total_drop_frac=0.034,
        n_ticks=16,
    )

    cfg_default = ap.AutopilotConfig(
        min_xsec_alpha_weight=0.08,
        enable_go_live_gate_scaling=False,
        max_single_sleeve_weight=0.45,
    )

    # 1. Default (enable_cusum_alpha_brake=False): bleeding sleeve untouched
    res_off = ap.run_autopilot_tick(
        client=None,
        data_root=data_root,
        state_dir=tmp_path / "ap_off",
        cfg=cfg_default,
        now_ms=now_ms,
        daily_closes={},
    )
    w_off = res_off["state"]["target_weights"]
    rt_off = res_off["state"]["risk_telemetry"]
    assert rt_off["cusum_decay_brake"]["enabled"] is False
    assert rt_off["cusum_decay_brake"]["braked_sleeves"] == []

    # 2. Opt-in via AutopilotConfig(enable_cusum_alpha_brake=True): bleeding sleeve sharply reduced
    cfg_on = ap.AutopilotConfig(
        min_xsec_alpha_weight=0.08,
        enable_go_live_gate_scaling=False,
        max_single_sleeve_weight=0.45,
        enable_cusum_alpha_brake=True,
    )
    res_on = ap.run_autopilot_tick(
        client=None,
        data_root=data_root,
        state_dir=tmp_path / "ap_on",
        cfg=cfg_on,
        now_ms=now_ms,
        daily_closes={},
    )
    w_on = res_on["state"]["target_weights"]
    rt_on = res_on["state"]["risk_telemetry"]
    brake = rt_on["cusum_decay_brake"]
    assert brake["enabled"] is True
    assert "xsec_alpha_paper" in brake["braked_sleeves"]
    assert brake["sleeves"]["xsec_alpha_paper"]["observations"] == 15
    assert brake["sleeves"]["xsec_alpha_paper"]["status"] in {"warn", "quarantine"}
    assert brake["sleeves"]["xsec_alpha_paper"]["budget_scale"] < 1.0
    assert w_on["xsec_alpha_paper"] < w_off["xsec_alpha_paper"] * 0.5
    assert sum(w_on.values()) == pytest.approx(1.0, abs=1e-4)

    # 3. Opt-in via env HL_AP_ENABLE_CUSUM_BRAKE=true, and explicit False overrides env
    monkeypatch.setenv("HL_AP_ENABLE_CUSUM_BRAKE", "true")
    res_env = ap.run_autopilot_tick(
        client=None,
        data_root=data_root,
        state_dir=tmp_path / "ap_env",
        cfg=cfg_default,
        now_ms=now_ms,
        daily_closes={},
    )
    assert res_env["state"]["target_weights"]["xsec_alpha_paper"] == pytest.approx(
        w_on["xsec_alpha_paper"], abs=1e-4
    )
    res_override_false = ap.run_autopilot_tick(
        client=None,
        data_root=data_root,
        state_dir=tmp_path / "ap_override_false",
        cfg=cfg_default,
        now_ms=now_ms,
        daily_closes={},
        enable_cusum_alpha_brake=False,
    )
    assert res_override_false["state"]["target_weights"]["xsec_alpha_paper"] == pytest.approx(
        w_off["xsec_alpha_paper"], abs=1e-4
    )

    # 4. docker-compose.v2-dev.yml enables HL_AP_ENABLE_CUSUM_BRAKE safely on both workers
    compose = yaml.safe_load((ROOT / "docker-compose.v2-dev.yml").read_text(encoding="utf-8"))
    for svc in ("worker-exec", "worker-batch"):
        env = compose["services"][svc]["environment"]
        assert env["HL_AP_ENABLE_CUSUM_BRAKE"] == "true"
        assert env["HL_ENABLE_TESTNET_EXECUTION"] == "false"
        assert env["HL_TELEGRAM_ENABLED"] == "false"


# =========================================================================== 3. Promotion Gate Drift Normalization


def _make_clean_row(ts_ms: int, **overrides: Any) -> dict[str, Any]:
    row: dict[str, Any] = {
        "observed_at_ms": ts_ms,
        "equity_usd": 250_000.0,
        "gross_intent_flow_usd": 80_000.0,
        "pretrade_netting_efficiency_pct": 18.0,
        "estimated_fee_savings_usd": 10.0,
        "net_dollar_frac": 0.002,
        "net_btc_beta": 0.005,
        "gross_leverage": 1.50,
        "solve_ms": 1.5,
        "converged": True,
        "treasury": {
            "required_margin_usd": 50_000.0,
            "free_collateral_usd": 200_000.0,
            "tier0_lending_usd": 192_500.0,
            "yield_stack_usd": 0.0,
            "hlp_vault_usd": 7_500.0,
            "unswept_cash_pct": 0.0,
            "hlp_weight": 0.03,
        },
    }
    row.update(overrides)
    return row


# =========================================================================== 4. Live Shadow Candidates Auto-Discovery


