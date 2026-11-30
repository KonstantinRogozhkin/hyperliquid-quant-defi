from __future__ import annotations

import json
from pathlib import Path

import pytest

from hl_quant import hl_autopilot as ap
from hl_quant import hl_testnet_executor as ex
from scripts.analytics import run_hl_testnet_executor as rte


def test_autopilot_default_idle_sweep_exceeds_35pct_base_reserve() -> None:
    """Default max_idle_reserve_weight=0.65 sweeps flat sleeves first above the 35% base reserve."""
    sleeves = {
        "spot_perp_paper": {"active": True, "deployed_frac": 0.65, "positions_count": 2, "returns": [0.0002] * 8},
        "cross_dex_paper": {"active": True, "deployed_frac": 0.0, "positions_count": 0, "returns": [0.0] * 8},
        "hip3_paper": {"active": True, "deployed_frac": 0.0, "positions_count": 0, "returns": [0.0] * 8},
        "stat_arb_paper": {"active": True, "deployed_frac": 0.30, "positions_count": 3, "returns": [0.0003] * 8},
        "hlp_savings_reserve": {"active": True, "apr_pct": 13.4, "deployed_frac": 1.0, "returns": []},
    }
    w_no_sweep = ap.compute_autopilot_target_weights(
        sleeves, cta_active=True, cfg=ap.AutopilotConfig(min_tier0_reserve_weight=0.30, enable_idle_sleeve_hlp_sweep=False)
    )
    w_sweep = ap.compute_autopilot_target_weights(
        sleeves, cta_active=True, cfg=ap.AutopilotConfig(min_tier0_reserve_weight=0.30, enable_idle_sleeve_hlp_sweep=True)
    )
    res_no = w_no_sweep["tier0_lending_reserve"] + w_no_sweep["hlp_savings_reserve"]
    res_yes = w_sweep["tier0_lending_reserve"] + w_sweep["hlp_savings_reserve"]
    assert res_no == pytest.approx(0.30, abs=1e-4)
    assert res_yes > 0.35
    assert res_yes <= 0.65 + 1e-4
    assert w_sweep["cross_dex_paper"] < w_no_sweep["cross_dex_paper"]
    assert w_sweep["stat_arb_paper"] < w_no_sweep["stat_arb_paper"]


def test_testnet_executor_loads_stat_arb_targets_from_reusable_module_and_data_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """resolve_executor_target_weights defaults to stat_arb when available, nets shared legs, and honors HL_DATA_DIR."""
    monkeypatch.delenv("HL_TESTNET_SIGNAL_SOURCE", raising=False)
    monkeypatch.delenv("HL_DATA_ROOT", raising=False)
    monkeypatch.setenv("HL_DATA_DIR", str(tmp_path))

    assert rte._default_paper_root() == tmp_path / "paper"

    sa_path = tmp_path / "paper" / "hl_stat_arb_paper" / "state.json"
    sa_path.parent.mkdir(parents=True, exist_ok=True)
    sa_path.write_text(
        json.dumps(
            {
                "equity_usd": 100_000.0,
                "positions": {
                    "HYPE/SOL": {"coin_a": "HYPE", "coin_b": "SOL", "sign_a": -1.0, "notional_a_usd": 10_000.0, "notional_b_usd": 10_000.0},
                    "SOL/SUI": {"coin_a": "SOL", "coin_b": "SUI", "sign_a": -1.0, "notional_a_usd": 10_000.0, "notional_b_usd": 10_000.0},
                    "kPEPE/DOGE": {"coin_a": "kPEPE", "coin_b": "DOGE", "sign_a": 1.0, "notional_a_usd": 5_000.0, "notional_b_usd": 5_000.0},
                },
            }
        ),
        encoding="utf-8",
    )
    mm_path = tmp_path / "paper" / "hl_metamodel" / "state.json"
    mm_path.parent.mkdir(parents=True, exist_ok=True)
    mm_path.write_text(json.dumps({"positions": {"SKY": {"hl_weight": 0.15}}}), encoding="utf-8")

    targets = ex.resolve_executor_target_weights(mm_path, None, stat_arb_state_json=sa_path)
    assert targets == {"HYPE": -0.1, "SUI": 0.1, "kPEPE": 0.05, "DOGE": -0.05}

    mm_targets = ex.resolve_executor_target_weights(
        mm_path, None, signal_source="metamodel", stat_arb_state_json=sa_path
    )
    assert mm_targets == {"SKY": 0.15}
