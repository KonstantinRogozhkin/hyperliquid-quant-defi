from __future__ import annotations

import json
from pathlib import Path

from hl_quant import hl_circuit_breaker as cb


def _write_h6(root: Path, events: list[dict[str, object]]) -> None:
    oc_dir = root / "hl_onchain_events"
    oc_dir.mkdir(parents=True, exist_ok=True)
    (oc_dir / "latest_snapshot.json").write_text(
        json.dumps({"ts_ms": 1_795_900_000_000, "h6_events": events}),
        encoding="utf-8",
    )


def test_single_micro_altcoin_h6_alert_does_not_trip_global_breaker(tmp_path: Path):
    """Single low-volume altcoin (e.g. WCT $5.6M vol) must not halt the entire desk."""
    t0 = 1_795_900_000_000
    _write_h6(
        tmp_path,
        [
            {
                "coin": "WCT",
                "stress_type": "ORACLE_DECOUPLING",
                "day_vol_usd": 5_660_000.0,
                "alert": True,
            }
        ],
    )
    st = cb.evaluate_global_circuit_breaker(tmp_path, now_ms=t0)
    assert st["tripped"] is False
    assert st["severity"] == "ok"
    assert st["reasons"] == []


def test_major_coin_or_broad_alt_contagion_trips_h6_breaker_and_clears_on_cfg_upgrade(tmp_path: Path):
    """Systemic coin (BTC) or >=3 simultaneous altcoin alerts trip DEGRADED; config_hash upgrade clears stale WCT cooldown."""
    t0 = 1_795_900_000_000

    # 1. Major coin BTC trips DEGRADED with coin name in detail
    _write_h6(tmp_path, [{"coin": "BTC", "stress_type": "CRASH_BOOK_STRESS", "day_vol_usd": 2_000_000_000.0, "alert": True}])
    st_btc = cb.evaluate_global_circuit_breaker(tmp_path, now_ms=t0)
    assert st_btc["tripped"] is True
    assert st_btc["severity"] == "degraded"
    assert "coins=BTC" in st_btc["reasons"][0]["detail"]

    # 2. Broad contagion (3 micro-altcoins simultaneously) trips DEGRADED
    _write_h6(
        tmp_path,
        [
            {"coin": "WCT", "stress_type": "ORACLE_DECOUPLING", "day_vol_usd": 5_000_000.0, "alert": True},
            {"coin": "WLFI", "stress_type": "ORACLE_DECOUPLING", "day_vol_usd": 8_000_000.0, "alert": True},
            {"coin": "TRUMP", "stress_type": "CRASH_BOOK_STRESS", "day_vol_usd": 12_000_000.0, "alert": True},
        ],
    )
    st_contagion = cb.evaluate_global_circuit_breaker(tmp_path, now_ms=t0 + 60_000)
    assert st_contagion["tripped"] is True
    assert "WCT,WLFI,TRUMP" in st_contagion["reasons"][0]["detail"]

    # 3. Stale degraded cooldown from an older config_hash clears immediately once signals are clean under new config
    (tmp_path / "circuit_breaker.json").write_text(
        json.dumps(
            {
                "tripped": True,
                "severity": "degraded",
                "manual_ack_required": False,
                "tripped_at_ms": t0,
                "cooldown_until_ms": t0 + 3_600_000,
                "config_hash": "legacy_hash_0000",
                "reasons": [{"source": "onchain_events", "code": "h6_critical_stress", "detail": "stress_type=ORACLE_DECOUPLING"}],
            }
        ),
        encoding="utf-8",
    )
    _write_h6(tmp_path, [{"coin": "WCT", "stress_type": "ORACLE_DECOUPLING", "day_vol_usd": 5_000_000.0, "alert": True}])
    st_upgraded = cb.evaluate_global_circuit_breaker(tmp_path, now_ms=t0 + 120_000)
    assert st_upgraded["tripped"] is False
    assert st_upgraded["severity"] == "ok"
