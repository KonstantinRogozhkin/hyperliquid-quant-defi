"""Paper MM must not book a phantom MTM loss when a HIP-3 equity perp re-denominates (split).

Regression for prod 2026-12-08 01:42 UTC: ``xyz:SNXX`` went 2.0828 -> ~16.5 (1:8 reverse split)
and the paper queue booked -$199.6 of inventory MTM on a ~$29 short, which is 87% of the
sleeve's whole -$229.7 since-inception loss.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from hl_quant import hl_mm_avellaneda_stoikov as mm


@pytest.mark.parametrize(
    ("coin", "prev_mid", "mid", "expected"),
    [
        ("xyz:SNXX", 2.0828, 16.5, True),  # 1:8 reverse split
        ("xyz:SNXX", 16.5, 1.65, True),  # 10:1 forward split
        ("io:NVDA", 100.0, 150.0, True),  # boundary: exactly 1.5x
        ("io:NVDA", 100.0, 140.0, False),  # big but plausible equity move
        ("io:NVDA", 100.0, 70.0, False),
        ("BTC", 60_000.0, 120_000.0, False),  # core perps never re-denominate
        ("xyz:SNXX", 0.0, 16.5, False),
        ("xyz:SNXX", float("nan"), 16.5, False),
        ("xyz:SNXX", 2.0, float("inf"), False),
    ],
)
def test_is_corporate_action_price_jump(coin: str, prev_mid: float, mid: float, expected: bool) -> None:
    assert mm.is_corporate_action_price_jump(coin, prev_mid, mid) is expected


def _seed_inventory(tmp_path: Path, coin: str, *, inventory_usd: float, last_mid_px: float, t_ms: int) -> None:
    summary_path = tmp_path / "hl_mm_testnet" / "summary.json"
    doc = json.loads(summary_path.read_text(encoding="utf-8"))
    doc["summaries"][coin] = {
        "coin": coin,
        "inventory_usd": inventory_usd,
        "last_mid_px": last_mid_px,
        "observed_at_ms": t_ms,
        "net_pnl_usd": 0.0,
        "fills_count": 12,
        "vw_markout_5s_bps": -1.0,
    }
    summary_path.write_text(json.dumps(doc), encoding="utf-8")


def test_paper_tick_split_on_dropped_coin_books_no_phantom_mtm(tmp_path: Path) -> None:
    t0 = 1_796_000_000_000
    params = mm.ASParams.retargeted_hip3_growth()
    keep = {"xyz:NVDA": ([(99.96, 100.0)], [(100.04, 100.0)])}
    mm.run_mm_paper_queue_tick(tmp_path, coins=("xyz:NVDA",), snapshots=keep, params=params, now_ms=t0)
    _seed_inventory(tmp_path, "xyz:SNXX", inventory_usd=-28.8, last_mid_px=2.0828, t_ms=t0)

    snaps = {**keep, "xyz:SNXX": ([(16.45, 100.0)], [(16.55, 100.0)])}
    res = mm.run_mm_paper_queue_tick(
        tmp_path, coins=("xyz:NVDA",), snapshots=snaps, params=params, now_ms=t0 + 900_000
    )
    s = res["summaries"]["xyz:SNXX"]
    assert s["halt_reason"] == "dropped_from_universe_unwind"
    assert s["inventory_usd"] == pytest.approx(0.0)
    assert s["cum_inventory_mtm_usd"] == pytest.approx(0.0, abs=1e-9)
    # Only the unwind spread + fee on $28.8 remain: cents, not -$199.6.
    assert -1.0 < s["net_pnl_usd"] <= 0.0
    assert s["last_mid_px"] == pytest.approx(16.5, rel=1e-3)


def test_paper_tick_split_on_active_coin_pauses_and_rebases(tmp_path: Path) -> None:
    t0 = 1_796_000_000_000
    params = mm.ASParams.retargeted_hip3_growth()
    snaps = {"xyz:SNXX": ([(2.0818, 100.0)], [(2.0838, 100.0)])}
    mm.run_mm_paper_queue_tick(tmp_path, coins=("xyz:SNXX",), snapshots=snaps, params=params, now_ms=t0)
    _seed_inventory(tmp_path, "xyz:SNXX", inventory_usd=-28.8, last_mid_px=2.0828, t_ms=t0)

    snaps2 = {"xyz:SNXX": ([(16.49, 100.0)], [(16.51, 100.0)])}
    res = mm.run_mm_paper_queue_tick(
        tmp_path, coins=("xyz:SNXX",), snapshots=snaps2, params=params, now_ms=t0 + 900_000
    )
    s = res["summaries"]["xyz:SNXX"]
    assert s["paused"] is True
    assert s["halt_reason"] == mm.PRICE_DISCONTINUITY_REBASE_REASON
    assert s["fills_count"] == 12  # no fills awarded on the jump
    assert s["inventory_usd"] == pytest.approx(-28.8)  # a split keeps the USD inventory value
    assert s["cum_inventory_mtm_usd"] == pytest.approx(0.0, abs=1e-9)
    assert s["net_pnl_usd"] == pytest.approx(0.0, abs=0.05)
    assert s["last_mid_px"] == pytest.approx(16.5, rel=1e-3)


def test_paper_tick_ordinary_hip3_move_still_marks_inventory(tmp_path: Path) -> None:
    """A large-but-plausible +20% move is a market move: the guard must not hide it."""
    t0 = 1_796_000_000_000
    params = mm.ASParams.retargeted_hip3_growth()
    keep = {"xyz:NVDA": ([(99.96, 100.0)], [(100.04, 100.0)])}
    mm.run_mm_paper_queue_tick(tmp_path, coins=("xyz:NVDA",), snapshots=keep, params=params, now_ms=t0)
    _seed_inventory(tmp_path, "xyz:SNXX", inventory_usd=-28.8, last_mid_px=2.0, t_ms=t0)

    snaps = {**keep, "xyz:SNXX": ([(2.399, 100.0)], [(2.401, 100.0)])}
    res = mm.run_mm_paper_queue_tick(
        tmp_path, coins=("xyz:NVDA",), snapshots=snaps, params=params, now_ms=t0 + 900_000
    )
    s = res["summaries"]["xyz:SNXX"]
    assert s["cum_inventory_mtm_usd"] == pytest.approx(-28.8 * 0.20, abs=0.01)


def test_ws_loop_split_rebases_seeded_inventory_without_phantom_mtm(tmp_path: Path) -> None:
    """Prod runs the persistent WS loop: the first book of a session is compared against last_mid_px."""
    import asyncio

    t0 = 1_796_000_000_000
    out = tmp_path / "hl_mm_paper_queue"
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(
        json.dumps(
            {
                "summaries": {
                    "xyz:SNXX": {
                        "coin": "xyz:SNXX",
                        "inventory_usd": -28.8,
                        "last_mid_px": 2.0828,
                        "observed_at_ms": t0 - 3 * 3_600_000,
                        "net_pnl_usd": 0.0,
                        "fills_count": 12,
                        "vw_markout_5s_bps": -1.0,
                    }
                },
                "starting_capital_usd": 10_000.0,
                "equity_usd": 10_000.0,
            }
        ),
        encoding="utf-8",
    )

    def _msgs():
        for i in range(2):
            yield {
                "channel": "l2Book",
                "data": {
                    "coin": "xyz:SNXX",
                    "time": t0 + i * 500,
                    "levels": [[{"px": "16.49", "sz": "500"}], [{"px": "16.51", "sz": "500"}]],
                },
            }

    res = asyncio.run(
        mm.run_mm_paper_ws_loop(
            tmp_path,
            coins=("xyz:SNXX",),
            params=mm.ASParams.mm_v31_hip3_growth(require_book_half_spread_ge_calibrated=False),
            ws_messages=_msgs(),
            growth_mode_by_coin={"xyz:SNXX": True},
        )
    )
    s = res["summaries"]["xyz:SNXX"]
    assert s["cum_inventory_mtm_usd"] == pytest.approx(0.0, abs=1e-6)
    assert s["net_pnl_usd"] > -1.0
    assert s["last_mid_px"] == pytest.approx(16.5, rel=1e-3)
