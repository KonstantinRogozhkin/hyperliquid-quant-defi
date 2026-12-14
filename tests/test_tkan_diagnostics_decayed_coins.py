"""T-KAN diagnostics must not count coins whose decay monitor already zeroed the tilt as live signal."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from hl_quant.diagnostics.health_sla import build_mm_feature_health
from hl_quant.diagnostics.mm import build_mm_diagnostics_payload
from hl_quant.diagnostics.reconciliation import build_doctor_diagnostics_payload


def _summary(coin: str, *, ic: float, tilt: float, decayed: bool) -> dict[str, Any]:
    return {
        "coin": coin,
        "tkan_alpha_ic": ic,
        "tkan_tilt_bps": tilt,
        "tkan_confidence_scale": 0.0 if decayed else 1.0,
        "tkan_decayed": decayed,
        "tkan_weights_loaded": True,
        "tkan_warmup_pct": 100.0,
        "maker_fee_bps": 0.3,
    }


def _session(*summaries: dict[str, Any]) -> dict[str, Any]:
    return {
        "active_universe": [s["coin"] for s in summaries],
        "tkan_weights_loaded": True,
        "summaries": {s["coin"]: s for s in summaries},
    }


def _write_session(root: Path, sess: dict[str, Any]) -> None:
    path = root / "hl_mm_paper_queue" / "summary.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(sess), encoding="utf-8")


def _ml_check(root: Path) -> dict[str, Any]:
    doctor = build_doctor_diagnostics_payload(root, mm_diag=build_mm_diagnostics_payload(root))
    return next(c for c in doctor["checks"] if c["check_id"] == "ML_ALPHA_DORMANT")


def test_decayed_coin_is_excluded_from_live_ic_and_dormant_check(tmp_path: Path) -> None:
    # Production shape: io:DRAM live with +IC, xyz:EWT gated by RollingAlphaDecayMonitor.
    _write_session(
        tmp_path,
        _session(
            _summary("io:DRAM", ic=0.1991, tilt=-0.6081, decayed=False),
            _summary("xyz:EWT", ic=-0.23, tilt=0.0, decayed=True),
        ),
    )
    health = build_mm_diagnostics_payload(tmp_path)["tkan_health"]
    assert health["rolling_ic_5s"] == 0.1991
    assert health["ic_by_coin"] == {"io:DRAM": 0.1991, "xyz:EWT": -0.23}
    assert health["decayed_coins"] == ["xyz:EWT"]
    assert _ml_check(tmp_path)["status"] == "OK"


def test_all_coins_decayed_still_surfaces_negative_ic(tmp_path: Path) -> None:
    _write_session(
        tmp_path,
        _session(
            _summary("io:DRAM", ic=-0.05, tilt=0.0, decayed=True),
            _summary("xyz:EWT", ic=-0.23, tilt=0.0, decayed=True),
        ),
    )
    health = build_mm_diagnostics_payload(tmp_path)["tkan_health"]
    assert health["rolling_ic_5s"] == -0.14
    check = _ml_check(tmp_path)
    assert check["status"] == "WARN"
    assert check["metric_value"] == -0.14


def test_live_negative_ic_still_warns(tmp_path: Path) -> None:
    _write_session(
        tmp_path,
        _session(
            _summary("io:DRAM", ic=0.05, tilt=-0.3, decayed=False),
            _summary("xyz:EWT", ic=-0.23, tilt=0.4, decayed=False),
        ),
    )
    assert build_mm_diagnostics_payload(tmp_path)["tkan_health"]["decayed_coins"] == []
    assert _ml_check(tmp_path)["status"] == "WARN"


def test_feature_health_does_not_count_decayed_ic_as_nonzero_signal() -> None:
    mixed = build_mm_feature_health(
        _session(
            _summary("io:DRAM", ic=0.1991, tilt=-0.6081, decayed=False),
            _summary("xyz:EWT", ic=-0.23, tilt=0.0, decayed=True),
        ),
        now_ms=1_800_000_000_000,
    )
    assert mixed["tkan_nonzero_coins_count"] == 1
    assert mixed["tkan_status"] == "active"

    gated = build_mm_feature_health(
        _session(_summary("xyz:EWT", ic=-0.23, tilt=0.0, decayed=True)),
        now_ms=1_800_000_000_000,
    )
    assert gated["tkan_nonzero_coins_count"] == 0
    assert gated["tkan_status"] == "dormant_zero_signal"
