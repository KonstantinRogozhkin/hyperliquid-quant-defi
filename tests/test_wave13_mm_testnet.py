from __future__ import annotations

from datetime import datetime, timezone
import importlib.util
import json
import os
from pathlib import Path
import time
from typing import Any

import httpx
import pytest

from hl_quant import hl_mm_avellaneda_stoikov as mm
from hl_quant import hl_testnet_executor as ex


def _load_script(rel_path: str, module_name: str) -> Any:
    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location(module_name, root / rel_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


# ---------------------------------------------------------------------------
# Track 4.1: Unified MM Universe (INV-09) & PR #159 Codex P2 fix
# ---------------------------------------------------------------------------


def test_unified_mm_universe_excludes_standard_hip3_and_prioritizes_active_calibration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    now_ms = 1_800_000_000_000
    _write_json(
        tmp_path / "hl_mm_calibration" / "calibration.json",
        {
            "xyz:GOLD": {
                "calibration_ok": True,
                "observed_at_ms": now_ms - 60_000,
                "r2_fit": 0.99,
                "implied_min_half_spread_bps": 1.0,
            },
            "xyz:MSTR": {
                "calibration_ok": True,
                "observed_at_ms": now_ms - 60_000,
                "r2_fit": 0.98,
                "implied_min_half_spread_bps": 1.0,
            },
            "io:ANTH": {
                "calibration_ok": True,
                "observed_at_ms": now_ms - 60_000,
                "r2_fit": 0.85,
                "implied_min_half_spread_bps": 1.8,
                "median_book_spread_bps": 6.0,
                "empirical_sigma_1s_bps": 2.5,  # stv < 1.5 -> bad_tier=1, still MUST beat uncalibrated!
                "maker_fee_bps": 0.3,
            },
            "io:NBIS": {
                "calibration_ok": True,
                "observed_at_ms": now_ms - 60_000,
                "r2_fit": 0.80,
                "implied_min_half_spread_bps": 2.0,
                "median_book_spread_bps": 8.0,
                "empirical_sigma_1s_bps": 1.0,
                "maker_fee_bps": 0.3,
            },
        },
    )

    def _mock_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        if body.get("type") == "l2Book":
            return httpx.Response(
                200,
                json={
                    "levels": [
                        [{"px": "99.95", "sz": "10.0"}],
                        [{"px": "100.05", "sz": "10.0"}],
                    ]
                },
            )
        return httpx.Response(200, json={})

    client = httpx.Client(transport=httpx.MockTransport(_mock_handler))
    params = mm.ASParams.retargeted_hip3_growth(
        hip3_growth_only=True,
        require_fresh_calibration=True,
    )
    # Even when explicit uncalibrated CLI coins are passed, fresh-calibrated fallback selects
    # eligible HIP-3 Growth coins (io:ANTH, io:NBIS) and NEVER Standard-fee xyz:GOLD / xyz:MSTR.
    res = mm.run_mm_paper_queue_tick(
        tmp_path,
        client=client,
        coins=("vntl:UNCAL",),
        params=params,
        now_ms=now_ms,
        max_calibration_age_hours=3.0,
    )
    assert set(res["active_universe"]) == {"io:ANTH", "io:NBIS"}
    assert "xyz:GOLD" not in res["active_universe"]
    assert "xyz:MSTR" not in res["active_universe"]
    assert (tmp_path / "hl_mm_universe.json").is_file()

    # _prioritize_calibrated_coins with require_fresh_calibration=True never ranks uncalibrated
    # above calibrated and never drops eligible coins when len(discovered) == 1.
    mm_tick = _load_script("scripts/analytics/run_hl_mm_paper_tick.py", "run_hl_mm_paper_tick_w13")
    ranked = mm_tick._prioritize_calibrated_coins(
        tmp_path,
        ("vntl:UNCAL",),
        hip3_growth_mode=True,
        max_calibration_age_hours=3.0,
        now_ms=now_ms,
        require_fresh_calibration=True,
    )
    assert "io:ANTH" in ranked
    assert "io:NBIS" in ranked
    assert "vntl:UNCAL" not in ranked or ranked.index("io:ANTH") < ranked.index("vntl:UNCAL")
    assert "vntl:UNCAL" not in ranked or ranked.index("io:NBIS") < ranked.index("vntl:UNCAL")

    # Calibration runner prioritizes active/candidate mm_paper_queue coins (io:ANTH) FIRST.
    mm_cal = _load_script("scripts/analytics/run_hl_mm_calibration.py", "run_hl_mm_calibration_w13")
    monkeypatch.setattr(mm_cal.mm, "discover_mm_target_coins", lambda *_a, **_kw: ("io:NEW1", "io:NEW2"))
    cal_coins = mm_cal.resolve_calibration_coins(
        "AUTO",
        capture_dir=tmp_path / "hl_mm_calibration",
        hip3_growth_mode=True,
        max_coins=4,
    )
    assert cal_coins[0] in {"io:ANTH", "io:NBIS"}
    assert "io:ANTH" in cal_coins
    assert "io:NEW1" in cal_coins


# ---------------------------------------------------------------------------
# Track 4.2: Asset-specific sigma_1s vol halt, session multipliers, max_quote_age_sec
# ---------------------------------------------------------------------------


def test_asset_vol_halt_non_crypto_only_and_session_multipliers_and_quote_age(tmp_path: Path) -> None:
    book_hip3 = mm.L2BookSnapshot(
        coin="io:ANTH",
        observed_ms=1_800_000_000_000,
        best_bid=99.95,
        best_ask=100.05,
        bid_sz1=10.0,
        ask_sz1=10.0,
        imbalance5=0.0,
        mid_px=100.0,
        microprice=100.0,
        book_spread_bps=10.0,
    )
    book_crypto = mm.L2BookSnapshot(
        coin="BTC",
        observed_ms=1_800_000_000_000,
        best_bid=99_995.0,
        best_ask=100_005.0,
        bid_sz1=5.0,
        ask_sz1=5.0,
        imbalance5=0.0,
        mid_px=100_000.0,
        microprice=100_000.0,
        book_spread_bps=1.0,
    )
    spec_hip3 = mm.AssetSpec(coin="io:ANTH", sz_decimals=2, max_leverage=10, growth_mode=True)
    spec_crypto = mm.AssetSpec(coin="BTC", sz_decimals=5, max_leverage=40)

    # Disabled by default (0.0) -> calm sigma_tau_bps=4.5 quotes normally
    calm_params = mm.ASParams(min_book_spread_bps=1.0)
    dec_calm = mm.compute_as_quotes(
        book_hip3, spec_hip3, inventory_sz=0.0, sigma_tau_bps=4.5, params=calm_params
    )
    assert dec_calm.halt_reason is None

    # Asset vol halt triggers ONLY on non-crypto HIP-3 coins
    vol_params = mm.ASParams(
        min_book_spread_bps=1.0,
        asset_vol_warn_sigma_1s_bps=3.0,
        asset_vol_halt_sigma_1s_bps=5.0,
    )
    dec_halt = mm.compute_as_quotes(
        book_hip3,
        spec_hip3,
        inventory_sz=0.0,
        sigma_tau_bps=12.0,
        params=vol_params,
        ewma_sigma_1s_bps=6.0,
    )
    assert dec_halt.halt_reason == "asset_vol_halt:6.00>5.00"
    assert dec_halt.bid_px is None and dec_halt.ask_px is None

    # Warn threshold -> 2.0x spread + 0.25x inv cap
    dec_warn = mm.compute_as_quotes(
        book_hip3,
        spec_hip3,
        inventory_sz=0.30,  # $30 >= 0.25 * $100 = $25 -> q_norm >= 1.2 -> one-sided unload!
        sigma_tau_bps=10.0,
        params=vol_params,
        ewma_sigma_1s_bps=4.0,
    )
    assert dec_warn.halt_reason is None
    assert dec_warn.q_norm == pytest.approx(1.2)
    assert dec_warn.bid_px is None  # capped at 0.25x inventory -> stops bidding
    assert dec_warn.ask_px is not None

    # Crypto coin is NOT halted by asset_vol_halt_sigma_1s_bps
    dec_btc = mm.compute_as_quotes(
        book_crypto,
        spec_crypto,
        inventory_sz=0.0,
        sigma_tau_bps=12.0,
        params=vol_params,
        ewma_sigma_1s_bps=10.0,
    )
    assert dec_btc.halt_reason is None

    # Session multipliers: Asia (weekday 03:00 UTC) and Weekend (Saturday 12:00 UTC)
    sess_params = mm.ASParams(asia_toxicity_mult=1.5, weekend_spread_mult=2.2)
    asia_ts = int(datetime(2026, 12, 2, 3, 0, tzinfo=timezone.utc).timestamp() * 1000)  # Wednesday
    wknd_ts = int(datetime(2026, 12, 5, 12, 0, tzinfo=timezone.utc).timestamp() * 1000)  # Saturday
    m_asia, p_asia = mm._resolve_session_vol_throttle(asia_ts, 5.0, sess_params, coin="io:ANTH")
    m_wknd, p_wknd = mm._resolve_session_vol_throttle(wknd_ts, 5.0, sess_params, coin="io:ANTH")
    assert p_asia is None and m_asia == pytest.approx(1.5)
    assert p_wknd is None and m_wknd == pytest.approx(2.2)

    # max_quote_age_sec ceiling (<= 2.0s) enforced on quote_refresh_ms / quote_lifetime_p50_ms
    age_params = mm.ASParams(max_quote_age_sec=5.0, min_book_spread_bps=1.0)
    res_age = mm.run_mm_paper_queue_tick(
        tmp_path,
        snapshots={"io:ANTH": ([(99.95, 10.0)], [(100.05, 10.0)])},
        params=age_params,
        now_ms=1_800_000_000_000,
        quote_refresh_ms=4_500.0,
    )
    assert res_age["summaries"]["io:ANTH"]["quote_lifetime_p50_ms"] <= 2_000.0

    # Hot-loop CPU latency guard: compute_as_quotes p50 < 20 us locally (50 us on shared CI runners)
    samples_ns: list[int] = []
    for _ in range(200):
        t0 = time.perf_counter_ns()
        mm.compute_as_quotes(book_hip3, spec_hip3, inventory_sz=0.0, sigma_tau_bps=4.5, params=calm_params)
        samples_ns.append(time.perf_counter_ns() - t0)
    samples_ns.sort()
    p50_us = samples_ns[len(samples_ns) // 2] / 1_000.0
    p50_limit_us = 50.0 if os.environ.get("CI") else 20.0
    assert p50_us < p50_limit_us, f"compute_as_quotes p50={p50_us:.2f} us >= {p50_limit_us:.0f} us"


# ---------------------------------------------------------------------------
# Track 4.3: Testnet Atomic Pair-Leg Completion & STP hardening
# ---------------------------------------------------------------------------


class _DummyTwoLegAdapter:
    def __init__(self) -> None:
        self.alo_orders: list[ex.PlannedOrder] = []
        self.ioc_orders: list[ex.PlannedOrder] = []
        self.cancelled: list[dict[str, Any]] = []
        self._oid = 100

    def place_bulk_alo_orders(self, orders: list[ex.PlannedOrder]) -> list[dict[str, Any]]:
        out = []
        for o in orders:
            self._oid += 1
            self.alo_orders.append(o)
            out.append({"status": "ok", "oid": self._oid, "coin": o.coin})
        return out

    def place_ioc_order(self, order: ex.PlannedOrder) -> dict[str, Any]:
        self.ioc_orders.append(order)
        return {"status": "ok", "response": {"type": "order", "data": {"statuses": [{"filled": {"totalSz": str(order.sz)}}]}}}

    def cancel_all_open_orders(self, open_orders: list[dict[str, Any]], *, fast: bool = False) -> list[dict[str, Any]]:
        self.cancelled.extend(open_orders)
        return [{"status": "ok"} for _ in open_orders]


def test_two_leg_sequential_mid_shift_chase_and_oracle_guard_and_slippage_collar() -> None:
    meta = {
        "AAA": ex.AssetSpec(coin="AAA", sz_decimals=2, max_leverage=10),
        "BBB": ex.AssetSpec(coin="BBB", sz_decimals=2, max_leverage=10),
    }
    leg_a = ex.PlannedOrder(coin="AAA", side="buy", limit_px=99.9, sz=1.0, notional_usd=99.9, tif="Alo")
    leg_b = ex.PlannedOrder(coin="BBB", side="sell", limit_px=100.1, sz=1.0, notional_usd=100.1, tif="Alo")

    # 1. Mid shift >= leg_chase_mid_shift_bps triggers early break & IOC completion within max_ioc_slippage_bps
    adapter = _DummyTwoLegAdapter()
    acct_calls = {"n": 0}

    def _fetch_acct() -> ex.AccountSnapshot:
        acct_calls["n"] += 1
        # leg_a filled immediately; leg_b stays open until cancelled
        if not adapter.cancelled:
            open_ords = [{"coin": "BBB", "oid": 102, "reduceOnly": False}] if acct_calls["n"] >= 2 else []
            return ex.AccountSnapshot(
                equity_usd=1000.0,
                free_margin_usd=800.0,
                positions_sz={"AAA": 1.0},
                open_orders=open_ords,
                observed_at_ms=1_800_000_000_000,
                position_notional_usd={"AAA": 100.0},
            )
        return ex.AccountSnapshot(
            equity_usd=1000.0,
            free_margin_usd=800.0,
            positions_sz={"AAA": 1.0},
            open_orders=[],
            observed_at_ms=1_800_000_000_000,
            position_notional_usd={"AAA": 100.0},
        )

    bbo_calls = {"n": 0}

    def _fetch_bbo(coins: list[str]) -> dict[str, tuple[float, float, int]]:
        bbo_calls["n"] += 1
        # Shift BBB mid by +10 bps (>= 5.0 bps) on second BBO poll
        bbb_mid = 100.0 if bbo_calls["n"] == 1 else 100.10
        return {
            "AAA": (99.95, 100.05, 1),
            "BBB": (bbb_mid - 0.05, bbb_mid + 0.05, 1),
        }

    clock = {"t": 0.0}
    limits = ex.RiskLimits(
        two_leg_sequential_mode=True,
        two_leg_first_leg_timeout_s=5.0,
        two_leg_second_leg_timeout_s=5.0,
        leg_chase_mid_shift_bps=5.0,
        ioc_chase_slippage_bps=25.0,
        max_ioc_slippage_bps=15.0,
        min_order_usd=10.0,
    )
    init_acct = ex.AccountSnapshot(
        equity_usd=1000.0,
        free_margin_usd=800.0,
        positions_sz={},
        open_orders=[],
        observed_at_ms=1_800_000_000_000,
    )
    res = ex._execute_two_leg_sequential(
        adapter,  # type: ignore[arg-type]
        [leg_a, leg_b],
        [],
        account=init_acct,
        meta=meta,
        bbo={"AAA": (99.95, 100.05, 1), "BBB": (99.95, 100.05, 1)},
        limits=limits,
        order_liquidity_key=lambda o: (0 if o.coin == "AAA" else 1, 0.0),
        fetch_account_fn=_fetch_acct,
        fetch_bbo_fn=_fetch_bbo,
        reference_px={"AAA": 100.0, "BBB": 100.08},
        sleep_fn=lambda s: clock.__setitem__("t", clock["t"] + s),
        monotonic_fn=lambda: clock["t"],
    )
    phases = [e["phase"] for e in res[2]["events"]]
    assert "second_leg_mid_shift_triggered" in phases
    assert len(adapter.ioc_orders) >= 1
    # Slippage collar clamped to max_ioc_slippage_bps=15.0 (not 25.0): sell >= 100.05 * (1 - 15e-4) = 99.8999
    assert adapter.ioc_orders[0].limit_px >= 99.89

    # 2. |mark - oracle| >= 50 bps blocks IOC completion/unwind
    adapter_guard = _DummyTwoLegAdapter()
    acct_calls_g = {"n": 0}

    def _fetch_acct_guard() -> ex.AccountSnapshot:
        acct_calls_g["n"] += 1
        open_ords = [{"coin": "BBB", "oid": 102, "reduceOnly": False}] if (not adapter_guard.cancelled and acct_calls_g["n"] >= 2) else []
        return ex.AccountSnapshot(
            equity_usd=1000.0,
            free_margin_usd=800.0,
            positions_sz={"AAA": 1.0},
            open_orders=open_ords,
            observed_at_ms=1_800_000_000_000,
            position_notional_usd={"AAA": 100.0},
        )

    bbo_calls_g = {"n": 0}

    def _fetch_bbo_guard(_coins: list[str]) -> dict[str, tuple[float, float, int]]:
        bbo_calls_g["n"] += 1
        bbb_mid = 100.0 if bbo_calls_g["n"] == 1 else 101.0
        return {"AAA": (100.95, 101.05, 1) if bbo_calls_g["n"] > 1 else (99.95, 100.05, 1), "BBB": (bbb_mid - 0.05, bbb_mid + 0.05, 1)}

    clock_g = {"t": 0.0}
    res_guard = ex._execute_two_leg_sequential(
        adapter_guard,  # type: ignore[arg-type]
        [leg_a, leg_b],
        [],
        account=init_acct,
        meta=meta,
        bbo={"AAA": (99.95, 100.05, 1), "BBB": (99.95, 100.05, 1)},
        limits=ex.RiskLimits(
            two_leg_sequential_mode=True,
            two_leg_first_leg_timeout_s=5.0,
            two_leg_second_leg_timeout_s=5.0,
            leg_chase_mid_shift_bps=5.0,
            min_order_usd=10.0,
        ),
        order_liquidity_key=lambda o: (0 if o.coin == "AAA" else 1, 0.0),
        fetch_account_fn=_fetch_acct_guard,
        fetch_bbo_fn=_fetch_bbo_guard,
        reference_px={"AAA": 100.0, "BBB": 100.0},
        sleep_fn=lambda s: clock_g.__setitem__("t", clock_g["t"] + s),
        monotonic_fn=lambda: clock_g["t"],
    )
    guard_phases = [e["phase"] for e in res_guard[2]["events"]]
    assert "ioc_oracle_guard_blocked" in guard_phases
    assert all(o.coin == "AAA" and o.reduce_only for o in adapter_guard.ioc_orders)


def test_reconcile_unhedged_leg_imbalance_blocks_ioc_on_stp_conflict() -> None:
    meta = {
        "AAA": ex.AssetSpec(coin="AAA", sz_decimals=2, max_leverage=10),
        "BBB": ex.AssetSpec(coin="BBB", sz_decimals=2, max_leverage=10),
    }
    adapter = _DummyTwoLegAdapter()
    acct = ex.AccountSnapshot(
        equity_usd=1000.0,
        free_margin_usd=800.0,
        positions_sz={"AAA": 1.0},
        open_orders=[],
        observed_at_ms=1_800_000_000_000,
        position_notional_usd={"AAA": 100.0},
    )
    # Sibling subaccount has resting bid on BBB at 100.50 and bid on AAA at 100.50 ->
    # any sell IOC on BBB or AAA crossing below 100.50 triggers STP conflict!
    sibling_orders = {
        "sub_sibling": [
            {"coin": "BBB", "side": "B", "limitPx": "100.50", "sz": "2.0"},
            {"coin": "AAA", "side": "B", "limitPx": "100.50", "sz": "2.0"},
        ]
    }
    out = ex.reconcile_unhedged_leg_imbalance(
        adapter,  # type: ignore[arg-type]
        meta,
        {"AAA": 0.10, "BBB": -0.10},
        fetch_account_fn=lambda: acct,
        fetch_bbo_fn=lambda _cs: {"AAA": (99.95, 100.05, 1), "BBB": (99.95, 100.05, 1)},
        limits=ex.RiskLimits(min_order_usd=10.0, ioc_chase_slippage_bps=5.0),
        leg_chase_timeout_s=0.0,
        sibling_open_orders_by_subaccount=sibling_orders,
        own_subaccount="sub_main",
        sleep_fn=lambda _s: None,
    )
    assert adapter.ioc_orders == []
    assert any(a.get("action") == "ioc_stp_blocked" for a in out["actions"])


def test_reconcile_unhedged_leg_imbalance_respects_max_ioc_slippage_bps() -> None:
    """reconcile_unhedged_leg_imbalance must cap IOC collar at min(ioc_chase_slippage_bps, max_ioc_slippage_bps)."""
    meta = {
        "AAA": ex.AssetSpec(coin="AAA", sz_decimals=2, max_leverage=10),
        "BBB": ex.AssetSpec(coin="BBB", sz_decimals=2, max_leverage=10),
    }
    adapter = _DummyTwoLegAdapter()
    acct = ex.AccountSnapshot(
        equity_usd=1000.0,
        free_margin_usd=800.0,
        positions_sz={"AAA": 1.0},
        open_orders=[],
        observed_at_ms=1_800_000_000_000,
        position_notional_usd={"AAA": 100.0},
    )
    ex.reconcile_unhedged_leg_imbalance(
        adapter,  # type: ignore[arg-type]
        meta,
        {"AAA": 0.10, "BBB": -0.10},
        fetch_account_fn=lambda: acct,
        fetch_bbo_fn=lambda _cs: {"AAA": (99.95, 100.05, 1), "BBB": (100.0, 100.05, 1)},
        fetch_reference_px_fn=lambda: {"AAA": 100.0, "BBB": 100.0},
        limits=ex.RiskLimits(
            min_order_usd=10.0,
            ioc_chase_slippage_bps=10.0,
            max_ioc_slippage_bps=2.0,
            max_entry_oracle_dev_pct=5.0,
            min_entry_top5_depth_usd=0.0,
            min_entry_depth_order_mult=0.0,
        ),
        leg_chase_timeout_s=0.0,
        sleep_fn=lambda _s: None,
    )
    assert len(adapter.ioc_orders) == 1
    assert adapter.ioc_orders[0].limit_px >= 99.98 - 1e-6
