"""Timed offline portfolio replay. Run serially with make check-portfolio."""

from __future__ import annotations

from collections import Counter
import json
import os
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import pandas as pd
import pytest

from hl_quant.autopilot.reserve_guard import QUOTE_FILE
from hl_quant.autopilot.risk_budget import DAY_MS, RESERVE, XS, PaperRiskPolicy, check_paper_book
from hl_quant.autopilot.tick import run_autopilot_tick
from hl_quant.hl_xsec_alpha_paper import run_xsec_alpha_paper_tick
from hl_quant.hl_xs_funding_shock_paper import default_xs_funding_shock_config
from hl_quant.common.io import write_json_atomic
from tests.invariants.carry_golden import first_mismatch, snapshot_files
from tests.synthetic_xs import make_synthetic_market

START = 20_500 * DAY_MS + 20 * 3_600_000
HOUR = 3_600_000
EXPECTED = Path(__file__).parents[1] / "fixtures" / "portfolio_replay.json"


# Milliseconds per completed unit, including persistence. The first round warms
# Arrow and filesystem caches. A single noisy sample cannot fail the p90 gate.
BUDGETS_MS = {"xs": (120, 200), "allocator": (150, 240), "watch": (6, 12)}
# Shared CI runners stall for whole scheduler slices: one pass has shown two
# ~250ms XS ticks next to a 74ms median. A budget miss re-times the same replay
# in a fresh directory and gates on each step's fastest pass. A stall rarely hits
# the same step twice; a real regression slows that step in every pass.
TIMING_PASSES = 3


def replay(root: Path, *, interrupt: bool = False) -> tuple[list[dict], dict[str, list[float]]]:
    """Exercise signal generation, live-size child positions, mark checks and durable NAV."""
    child = root / f"hl_{XS[0]}"
    cfg = default_xs_funding_shock_config()
    write_json_atomic(
        root / "hl_autopilot/state.json",
        {
            "starting_capital_usd": 250000,
            "net_equity_usd": 250000,
            "gross_equity_usd": 250000,
            "last_tick_ms": START - HOUR,
            "last_rebalance_ms": START - HOUR,
            "last_sleeve_equities": {XS[0]: cfg.starting_capital_usd},
            "sleeve_allocations_usd": {XS[0]: 25000, RESERVE: 225000},
        },
    )
    samples: dict[str, list[float]] = {"xs": [], "allocator": [], "watch": []}
    rows = []
    replace = os.replace

    def stop_before_checkpoint(source, target, *args, **kwargs):
        if Path(target) == root / "hl_autopilot" / "state.json":
            raise OSError("interrupted portfolio publication")
        return replace(source, target, *args, **kwargs)

    for step in range(11):
        now = START + step * HOUR
        # Replay the existing healthy-reserve baseline with fresh simulated inputs.
        write_json_atomic(root / QUOTE_FILE, {"observed_ms": now, "deviation_bps": 0})
        write_json_atomic(root / "hl_hyperevm_defi/snapshot.json", {"observed_at_ms": now})
        write_json_atomic(root / "hl_hyperevm_yield_stack/snapshot.json", {"inputs": {"observed_at_ms": now}})
        ctx, candles, funding = make_synthetic_market(now, n_hours=300, seed_offset=step)
        mids = {k: v["mark_px"] for k, v in ctx.items()}
        started = perf_counter_ns()
        result = run_xsec_alpha_paper_tick(
            state_dir=child,
            cfg=cfg,
            now_ms=now,
            live_ctxs=ctx,
            candles_by_coin=candles,
            funding_by_coin=funding,
            force_rebalance=True,
        )
        after_xs = perf_counter_ns()
        inputs = dict(
            data_root=root,
            now_ms=now + 10_000,
            risk_policy=PaperRiskPolicy(),
            market_snapshot={"closes": {"BTC": [mids["BTC"]] * 80}, "mids": mids, "funding": {}},
        )
        if interrupt and step == 4:
            # First tick of the next UTC day. The history has been installed but
            # the previous NAV still owns state.json. Retry must finish this tick.
            with pytest.MonkeyPatch.context() as patch:
                patch.setattr(os, "replace", stop_before_checkpoint)
                with pytest.raises(OSError, match="interrupted portfolio publication"):
                    run_autopilot_tick(**inputs)
        fund = run_autopilot_tick(**inputs)
        after_fund = perf_counter_ns()
        if interrupt and step == 4:
            assert fund["status"] == "duplicate_tick_skipped"
        check_paper_book(root, now_ms=now + 60_000, mids=mids)
        after_watch = perf_counter_ns()
        if step:
            samples["xs"].append((after_xs - started) / 1e6)
            samples["allocator"].append((after_fund - after_xs) / 1e6)
            samples["watch"].append((after_watch - after_fund) / 1e6)
        assert not result["skipped"]
        watch = json.loads((root / "hl_autopilot/risk_watch.json").read_text())
        assert watch["quotes_received"] == watch["quotes_required"] > 0
        assert watch["base_tick_ms"] == now + 10_000
        assert fund["state"]["last_tick_ms"] == now + 10_000
        tick = result["tick"]
        rows.append(
            {
                "actions": dict(Counter(row["action"] for row in result["trades"])),
                "positions": {k: p["signed_notional_usd"] for k, p in sorted(result["state"]["positions"].items())},
                "account": {
                    k: tick[k]
                    for k in (
                        "equity_usd",
                        "tick_net_pnl_usd",
                        "tick_funding_usd",
                        "tick_price_pnl_usd",
                        "tick_costs_usd",
                        "tick_reserve_yield_usd",
                        "margin_locked_usd",
                        "rebalance_turnover_usd",
                    )
                },
                "fund_nav": round(fund["state"]["net_equity_usd"], 4),
            }
        )
    for directory, key in ((child, "ts_ms"), (root / "hl_autopilot", "tick_ms")):
        ticks = pd.read_parquet(directory / "ticks.parquet")
        assert len(ticks) == len(rows) and ticks[key].is_unique and ticks[key].is_monotonic_increasing
    return rows, samples


def budget_misses(samples: dict[str, list[float]]) -> list[str]:
    misses = []
    for name, (median_limit, p90_limit) in BUDGETS_MS.items():
        values = sorted(samples[name])
        assert len(values) == 10
        p50, p90 = median(values), values[8]
        print(f"{name} p50={p50:.2f}ms p90={p90:.2f}ms")
        if p50 > median_limit:
            misses.append(f"{name} median {p50:.2f}ms exceeds {median_limit}ms")
        if p90 > p90_limit:
            misses.append(f"{name} p90 {p90:.2f}ms exceeds {p90_limit}ms")
    return misses


def test_portfolio_replay(tmp_path: Path) -> None:
    rows, samples = replay(tmp_path / "pass1")
    expected = json.loads(EXPECTED.read_text(encoding="utf-8"))
    for index, (actual, baseline) in enumerate(zip(rows, expected, strict=True)):
        assert actual["actions"] == baseline["actions"], index
        for field in ("positions", "account"):
            assert actual[field] == pytest.approx(baseline[field], abs=0.0001, rel=0), (index, field)
        assert actual["fund_nav"] == pytest.approx(baseline["fund_nav"], abs=0.0001, rel=0), index
    misses = budget_misses(samples)
    for attempt in range(2, TIMING_PASSES + 1):
        if not misses:
            break
        print(f"re-timing pass {attempt}: {'; '.join(misses)}")
        _, again = replay(tmp_path / f"pass{attempt}")
        samples = {k: [min(a, b) for a, b in zip(v, again[k], strict=True)] for k, v in samples.items()}
        misses = budget_misses(samples)
    assert not misses, "; ".join(misses)


def test_utc_rollover_recovery_matches_uninterrupted_portfolio(tmp_path: Path) -> None:
    clean, interrupted = tmp_path / "clean", tmp_path / "interrupted"
    replay(clean)
    replay(interrupted, interrupt=True)
    mismatch = first_mismatch(snapshot_files(clean), snapshot_files(interrupted))
    assert mismatch is None, mismatch
