"""Regressions of the 2026-12-25 audit: circuit breaker inputs, Testnet execution, its audit log and reports."""

from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Any

import pytest

from hl_quant import hl_circuit_breaker as cb
from hl_quant import hl_hyperevm_defi as evm
from hl_quant import hl_liquidation_and_funding_alpha as liq
from hl_quant import hl_onchain_event_alpha as oea
from hl_quant.apps.testnet_executor.config import _load_h6_stressed_coins
from hl_quant.execution.fund_halt import fund_entry_halt

T0 = 1_798_128_000_000
MIN = 60_000
BTC_CRASH = {"coin": "BTC", "alert": True, "stress_type": "CRASH_BOOK_STRESS", "day_vol_usd": 2e9}


def _write(path: Path, doc: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(doc if isinstance(doc, str) else json.dumps(doc), encoding="utf-8")
    return path


# --------------------------------------------------------------------------- H6 feed of the circuit breaker


def _scan(root: Path, ts_ms: int, *events: dict[str, Any]) -> Path:
    return _write(root / "hl_onchain_events" / "latest_snapshot.json", {"ts_ms": ts_ms, "h6_events": list(events)})


def _codes(root: Path, now_ms: int, *, fund: bool = True) -> str:
    cb.evaluate_global_circuit_breaker(root, now_ms=now_ms)
    return cb.is_entries_halted(root, now_ms=now_ms, fund=fund)[1]


def test_a_stopped_stress_scan_stops_entries_until_it_is_back(tmp_path: Path) -> None:
    _scan(tmp_path, T0)
    assert _codes(tmp_path, T0 + 44 * MIN) == ""
    late = T0 + 46 * MIN
    assert _codes(tmp_path, late) == _codes(tmp_path, late, fund=False) == "h6_feed_stale"
    # A book that renews the evaluation by itself gets the same answer: the evaluation is new, its data is not.
    assert fund_entry_halt(tmp_path, late + 60 * MIN) == "h6_feed_stale"
    # No pause afterwards: the outage was ours, not the market's.
    back = late + 90 * MIN
    _scan(tmp_path, back)
    assert _codes(tmp_path, back) == _codes(tmp_path, back, fund=False) == ""


@pytest.mark.parametrize("doc", ['{"ts_ms": 17', {"h6_events": []}, "[]"])
def test_an_unreadable_stress_scan_is_not_a_calm_market(tmp_path: Path, doc: Any) -> None:
    _write(tmp_path / "hl_onchain_events" / "latest_snapshot.json", doc)
    assert _codes(tmp_path, T0) == "h6_feed_stale"


def test_a_missing_scan_file_is_a_desk_without_the_scan(tmp_path: Path) -> None:
    assert _codes(tmp_path, T0) == ""


def test_an_outage_of_the_scan_neither_shortens_nor_restarts_a_market_pause(tmp_path: Path) -> None:
    _scan(tmp_path, T0, BTC_CRASH)
    assert _codes(tmp_path, T0) == "h6_critical_stress"
    assert _codes(tmp_path, T0 + 50 * MIN) == "h6_critical_stress,h6_feed_stale"
    _scan(tmp_path, T0 + 55 * MIN)
    assert _codes(tmp_path, T0 + 55 * MIN) == "h6_critical_stress"
    assert _codes(tmp_path, T0 + 61 * MIN) == _codes(tmp_path, T0 + 61 * MIN, fund=False) == ""


def test_an_old_alert_is_reported_as_a_dead_scan(tmp_path: Path) -> None:
    """It used to hold the fund as a market stress for as long as the scan was down."""
    path = _scan(tmp_path, T0, BTC_CRASH)
    assert _codes(tmp_path, T0 + 3 * 24 * 60 * MIN) == "h6_feed_stale"
    assert _load_h6_stressed_coins(path) == set()
    assert _load_h6_stressed_coins(_scan(tmp_path, int(time.time() * 1000), BTC_CRASH)) == {"BTC"}


def _perp(px: float, *, mid_bps: float = 0.0, oracle_gap_bps: float = 0.0, funding_apr_pct: float = 0.0, vol: float = 2e9) -> dict[str, float]:
    return {
        "mark_px": px, "mid_px": px * (1 + mid_bps / 1e4), "oracle_px": px / (1 + oracle_gap_bps / 1e4),
        "funding_hourly": funding_apr_pct / 100 / 24 / 365, "day_vol_usd": vol,
    }


def _liq_snap() -> liq.LiquidationAndFundingAlphaSnapshot:
    return liq.LiquidationAndFundingAlphaSnapshot(
        observed_at_ms=T0, whales_scanned=60, whales_with_positions=30, liq_positions_count=0, clusters=[], funding_micro=[]
    )


def _evm_snap() -> evm.HyperEVMDefiSnapshot:
    chain = evm.HyperEVMChainHealth(
        chain_id=999, block_number=1, gas_price_gwei=0.1, rpc_latency_ms=80.0, l1_block_number=1, usdt0_per_usdc=1.0,
        usdt0_peg_discount_bps=0.0, stable_peg_source="test",
    )
    return evm.HyperEVMDefiSnapshot(
        observed_at_ms=T0, chain=chain, evm_arb=[], l1_read_oracles=[], spot_perp_basis=[], vaults=[], extreme_funding=[]
    )


def _vault(coin: str, usd: float) -> dict[str, Any]:
    return {
        "marginSummary": {"accountValue": "150000000"},
        "assetPositions": [{"position": {"coin": coin, "szi": str(usd / 100), "positionValue": str(abs(usd)), "unrealizedPnl": "0"}}],
    }


def _onchain_tick(root: Path, now_ms: int, perps: dict[str, Any], **kw: Any) -> dict[str, Any]:
    args: dict[str, Any] = {"liq_snap": _liq_snap(), "evm_snap": _evm_snap(), "hlp_child_states": [_vault("ETH", 1.5e6)], "hlp_tvl_usd": 1.5e8}
    marks = {c: p["mark_px"] for c, p in perps.items()}
    return oea.run_onchain_event_tick(
        state_dir=root / "hl_onchain_events", now_ms=now_ms, perps_raw=perps, mark_prices=marks, evm_snapshot_max_age_sec=0,
        **{**args, **kw},
    )


@pytest.mark.parametrize("dead", ["evm_snap", "hlp_child_states", "liq_snap"])
def test_market_stress_reaches_the_breaker_when_another_source_of_the_scan_is_down(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, dead: str
) -> None:
    def down(*_a: Any, **_k: Any) -> Any:
        raise RuntimeError("source down")

    monkeypatch.setattr(evm, "run_hyperevm_defi_scan", down)
    monkeypatch.setattr(oea, "fetch_hlp_vault_telemetry", down)
    monkeypatch.setattr(liq, "run_liquidation_and_funding_alpha_scan", down)
    calm = {"BTC": _perp(100.0), "ETH": _perp(100.0)}
    _onchain_tick(tmp_path, T0, calm)
    crash = {**calm, "BTC": _perp(100.0, mid_bps=-120.0)}
    with pytest.raises(RuntimeError):  # the job still fails and reports itself
        _onchain_tick(tmp_path, T0 + 60 * MIN, crash, **{dead: None})
    assert _codes(tmp_path, T0 + 61 * MIN) == "h6_critical_stress"
    snap = json.loads((tmp_path / "hl_onchain_events" / "latest_snapshot.json").read_text())
    assert snap["ts_ms"] == T0 and snap["h5_events"][0]["coin"] == "ETH"  # the other parts keep their own age


@pytest.mark.parametrize("coin", ["BTC", "ETH", "SOL", "HYPE"])
def test_a_lasting_gap_from_the_oracle_in_a_major_stays_a_stress(tmp_path: Path, coin: str) -> None:
    """After minutes of a gap the funding goes past 150% APR; that used to turn the alarm into "crowded funding"."""
    for minute, apr in ((0, 0.0), (15, -900.0), (30, -3230.0), (45, -3230.0)):
        _onchain_tick(tmp_path, T0 + minute * MIN, {coin: _perp(100.0, oracle_gap_bps=-60.0, funding_apr_pct=apr)})
        doc = cb.evaluate_global_circuit_breaker(tmp_path, now_ms=T0 + minute * MIN)
        assert doc["fund"]["reasons"][0]["code"] == "h6_critical_stress"
        assert doc["fund"]["cooldown_until_ms"] == T0 + (minute + 60) * MIN


def test_a_small_coin_keeps_its_crowded_funding_discount(tmp_path: Path) -> None:
    row = _onchain_tick(tmp_path, T0, {"INIT": _perp(1.0, oracle_gap_bps=-60.0, funding_apr_pct=-494.0, vol=2e7)})["h6_events"][0]
    assert (row["stress_type"], row["alert"]) == ("CROWDED_FUNDING_BASIS", False)


def test_a_silent_hlp_vault_keeps_the_last_skew_instead_of_reporting_none(tmp_path: Path) -> None:
    perps = {"BTC": _perp(100.0), "ETH": _perp(100.0)}
    _onchain_tick(tmp_path, T0, perps)
    kept = _onchain_tick(tmp_path, T0 + 15 * MIN, perps, hlp_child_states=[])
    assert [(r["coin"], r["ts_ms"], r["hlp_net_usd"]) for r in kept["h5_events"]] == [("ETH", T0, 1.5e6)]
    assert kept["total_logged"]["h5"] == 1  # a kept row is not a new observation
    empty = {"marginSummary": {"accountValue": "150000000"}, "assetPositions": []}
    assert _onchain_tick(tmp_path, T0 + 30 * MIN, perps, hlp_child_states=[empty])["h5_events"] == []
    _onchain_tick(tmp_path, T0 + 45 * MIN, perps)
    assert _onchain_tick(tmp_path, T0 + 106 * MIN, perps, hlp_child_states=[])["h5_events"] == []  # an hour is the limit
