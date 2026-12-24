"""Регрессии аудита 24 декабря: исправления на стыке областей (отчёт tails)."""

from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import re
from types import SimpleNamespace
from typing import Any

import httpx
import pandas as pd
import pytest
from click.testing import Result
from typer.testing import CliRunner
import yaml

from hl_quant import cross_dex_scanner as cds
from hl_quant import hl_autopilot as ap
from hl_quant import hl_cex_dex_paper as cdx
from hl_quant import hl_funding_settlement_study as settlement
from hl_quant import hl_hyperevm_defi as evm
from hl_quant import hl_liquidation_and_funding_alpha as liq
from hl_quant import hl_micro_alpha_paper as ma
from hl_quant import hl_onchain_event_alpha as oea
from hl_quant import hl_spot_perp_arb as spa
from hl_quant import hl_stat_arb_paper as sa
from hl_quant.apps.cross_dex.market import with_held_intervals
from hl_quant.apps.xsec.market import HISTORY_CACHE_HOURS
from hl_quant.autopilot.ai_council.packet import FundStatePacket, record_episode_snapshot
from hl_quant.autopilot.portfolios import load_portfolio_specs, run_portfolio_ticks
from hl_quant.autopilot.portfolios.cohort import AI_ARENA_COHORT, cohort_arms
from hl_quant.autopilot.portfolios.worker import tick_urgent_portfolios
from hl_quant.common.io import write_json_atomic
from hl_quant.diagnostics.doctor import evaluate_system_invariants
from hl_quant.diagnostics.telemetry.attribution import build_autopilot_attribution_payload
from hl_quant.data.ticker_order import ticker_order
from hl_quant.live_desk import LiveDeskService
from hl_quant.scheduler import WorkerScheduler, build_job_specs
from hl_quant.telegram_ai_explainer import _describe_h6_row
from hl_quant.telemetry.collectors.autopilot import collect_crisis_cta_row
from hl_quant.telemetry.core import _PromBuilder
from scripts.analytics import run_cross_dex_arb_scan as scan_script
from tests.test_audit_0ded5a8_autopilot_statarb import _flat_closes, _seed_reserves
from tests.test_audit_dec24_carry import WED, _aster_entry, _deep, _q
from tests.test_audit_dec24_payback import NOW_MS, _reserve_inputs
from tests.test_live_stop_watch import _write_breach

ROOT = Path(__file__).resolve().parents[1]
HOUR_MS = 3_600_000

# ------------------------------------------------------------------------------------------- CI filter

MIRROR_TEST = "frontend/src/__tests__/strategyPolicyMirror.test.ts"
# Read by the mirror test, but a pull request that touches only them still skips the frontend job.
MIRROR_FILES_OUTSIDE_FILTER = {
    "scripts/analytics/run_hl_hip3_paper_tick.py",
    "scripts/analytics/run_hl_spot_perp_paper_tick.py",
}


def test_ci_runs_frontend_tests_for_the_files_the_mirror_test_reads() -> None:
    steps = yaml.safe_load((ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8"))["jobs"]["frontend"]["steps"]
    script = next(s["run"] for s in steps if s.get("id") == "changes")
    match = re.search(r"grep -Eq '([^']+)'; then\s+echo \"run_fe=true\"", script)
    assert match
    run_fe = re.compile(match.group(1))

    source = (ROOT / MIRROR_TEST).read_text(encoding="utf-8")
    listed = [path for block in re.findall(r"\[([^\[\]]*)\]\.map\(repoFile\)", source) for path in re.findall(r'"([^"]+)"', block)]
    assert source.count("repoFile)") == 2 and len(listed) == 11  # a new way to read a file must be parsed here too
    assert all((ROOT / path).is_file() for path in listed)
    assert {path for path in listed if not run_fe.search(path)} == MIRROR_FILES_OUTSIDE_FILTER
    assert run_fe.search("config/portfolios/evidence.yaml")
    assert not run_fe.search("src/hl_quant/scheduling/runner.py")
    assert not run_fe.search("config/envs/prod.yaml")


# ------------------------------------------------------------------------- partial ticks of a worker job


def _worker(tmp_path: Path, exit_codes: dict[str, list[int]], alerts: list[str] | None = None) -> WorkerScheduler:
    """Scripted runner: exit codes per script name, 0 once a script's list is exhausted."""

    def runner(cmd: list[str], env: dict[str, str], timeout: float) -> int:
        codes = exit_codes.get(Path(cmd[1]).name) or [0]
        return codes.pop(0)

    return WorkerScheduler(
        data_dir=tmp_path,
        runner=runner,
        telegram_enabled=alerts is not None,
        alert_sender=alerts.append if alerts is not None else None,
        dependency_wait_s={},
        readonly_retries=0,
    )


COMBINER_SCRIPT = "run_hl_xs_meta_combiner_tick.py"
EXIT_ONLY_SCRIPT = "run_hl_xs_sleeve_exit_only_tick.py"
SHOCK_RUN = "exit-only xs_funding_shock_paper"


def _stop_breach(worker: WorkerScheduler, at: datetime) -> list[str]:
    now_ms = int(at.timestamp() * 1000)
    _write_breach(worker, now_ms, ["hl_xs_funding_shock_paper"])
    return worker.check_live_stops_once(now_ms=now_ms)


@pytest.fixture
def combiner_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HL_USE_XS_META_COMBINER", "true")


T0 = datetime(2027, 1, 5, 10, 25, tzinfo=timezone.utc)


def test_exit_only_tick_does_not_heal_a_failed_combiner(tmp_path: Path, combiner_env: None) -> None:
    alerts: list[str] = []
    worker = _worker(tmp_path, {COMBINER_SCRIPT: [1]}, alerts)
    job = next(j for j in worker.jobs if j.name == "xs_meta_combiner")
    assert worker.run_job(job) == 1
    before = dict(worker._state[job.name])
    started = worker._last_started_dt[job.name]
    assert before["state"] == "failed" and len(alerts) == 1

    assert _stop_breach(worker, T0) == ["xs_funding_shock_paper"]
    after = dict(worker._state[job.name])
    runs = after.pop("partial_runs")
    assert {k: after[k] for k in before if k != "next_run_utc"} == {k: v for k, v in before.items() if k != "next_run_utc"}
    assert worker._last_started_dt[job.name] == started
    assert len(alerts) == 1  # no "recovered"
    assert (runs[SHOCK_RUN]["state"], runs[SHOCK_RUN]["runs_ok"]) == ("ok", 1)

    # The next full batch does recover it, and the record survives a restart of the worker.
    assert worker.run_job(job) == 0
    assert len(alerts) == 2 and "восстановлен xs_meta_combiner<" in alerts[1]
    restarted = _worker(tmp_path, {})
    assert restarted._state[job.name]["partial_runs"][SHOCK_RUN]["runs_ok"] == 1


def test_failed_exit_only_tick_alerts_on_its_own_and_leaves_the_combiner_ok(tmp_path: Path, combiner_env: None) -> None:
    alerts: list[str] = []
    worker = _worker(tmp_path, {EXIT_ONLY_SCRIPT: [1]}, alerts)
    job = next(j for j in worker.jobs if j.name == "xs_meta_combiner")
    assert worker.run_job(job) == 0
    _stop_breach(worker, T0)
    entry = worker._state[job.name]
    assert (entry["state"], entry["runs_failed"], entry["last_error"]) == ("ok", 0, None)
    assert entry["partial_runs"][SHOCK_RUN]["state"] == "failed"
    assert len(alerts) == 1 and f"сбой xs_meta_combiner ({SHOCK_RUN})" in alerts[0]
    last = json.loads(worker.runs_log_path.read_text(encoding="utf-8").splitlines()[-1])
    assert (last["job"], last["partial"], last["state"]) == ("xs_meta_combiner", SHOCK_RUN, "failed")

    _stop_breach(worker, T0 + timedelta(minutes=2))
    assert len(alerts) == 2 and f"восстановлен xs_meta_combiner ({SHOCK_RUN})" in alerts[1]


def test_exit_only_tick_does_not_count_as_the_scheduled_one(
    tmp_path: Path, combiner_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    worker = _worker(tmp_path, {})
    worker.jobs = [j for j in worker.jobs if j.name == "xs_meta_combiner"]
    monkeypatch.setattr(worker, "_slot_waits_for_pickup", lambda _job, _now: False)
    slot = (datetime.now(tz=timezone.utc) - timedelta(hours=2)).replace(minute=5, second=0, microsecond=0)
    worker.collect_due_jobs(slot - timedelta(minutes=1))
    _stop_breach(worker, slot + timedelta(seconds=5))
    assert [job.name for job, _ in worker.collect_due_jobs(slot + timedelta(seconds=10))] == ["xs_meta_combiner"]


def test_urgent_portfolio_tick_keeps_the_state_of_the_portfolio_job(tmp_path: Path) -> None:
    worker = _worker(tmp_path, {"run_hl_fund_portfolios_tick.py": [1, 0]})
    job = next(j for j in worker.jobs if j.name == "fund_portfolios")
    assert worker.run_job(job) == 1
    assert tick_urgent_portfolios(worker, ["evidence"], int(T0.timestamp() * 1000)) == ["evidence"]
    entry = worker._state["fund_portfolios"]
    assert (entry["state"], entry["runs_ok"], entry["last_trigger"]) == ("failed", 0, "cron")
    assert entry["partial_runs"]["urgent portfolio"]["last_trigger"] == "risk_watch"


# ------------------------------------------------------------------------------ shared funding cache


def test_settlement_study_keeps_the_funding_history_the_combiner_needs(tmp_path: Path) -> None:
    now_ms = int(T0.timestamp() * 1000)
    start = now_ms - 45 * 24 * HOUR_MS
    rows = {start + h * HOUR_MS: {"time": start + h * HOUR_MS, "fundingRate": "0.00001"} for h in range(45 * 24)}
    settlement._save_shared_funding_cache(
        tmp_path, "SOL", by_ts=rows, fetched_start_ms=start, fetched_end_ms=now_ms, now_ms=now_ms
    )
    cached = json.loads((tmp_path / "SOL.json").read_text(encoding="utf-8"))
    assert now_ms - cached["fetched_start_ms"] == HISTORY_CACHE_HOURS * HOUR_MS
    assert cached["fetched_start_ms"] <= now_ms - 864 * HOUR_MS  # the longest request (promoted pool)


# ---------------------------------------------------------------------- tail sweep in the rebalance log


def _swept_fund(root: Path) -> tuple[list[dict[str, Any]], int]:
    """Six hourly ticks of a fund whose 0.4% XS leftover is swept off-cycle; the book loses 2% an hour from hour 2."""
    sid, folder, weight, nav = "xs_session_vol_paper", "hl_xs_session_vol_paper", 0.004, 250_000.0
    t0 = int(T0.timestamp() * 1000)
    fund_dir = root / "hl_autopilot"
    fund_dir.mkdir(parents=True)
    _seed_reserves(root, tier0_apr=5.0, hlp_apr=1.0, ys_apr=1.0)
    book = [(t0 - h * HOUR_MS, 49_500.0) for h in range(30, -1, -1)]

    def write_book() -> None:
        rows = [{"tick_ms": t, "ts_ms": t, "equity_usd": eq} for t, eq in book]
        (root / folder).mkdir(exist_ok=True)
        pd.DataFrame(rows).to_parquet(root / folder / "ticks.parquet", index=False)
        legs = {
            coin: {"coin": coin, "qty": qty, "entry_px": px, "last_mark_px": px, "signed_notional_usd": qty * px}
            for coin, qty, px in (("SOL", -100.0, 150.0), ("ETH", 5.0, 3_000.0))
        }
        doc = {"starting_capital_usd": 50_000.0, "equity_usd": book[-1][1], "last_tick_ms": book[-1][0], "positions": legs}
        doc |= {"gross_notional_usd": 30_000.0, "gross_leverage": 0.6}
        (root / folder / "state.json").write_text(json.dumps(doc), encoding="utf-8")

    write_book()
    held = {sid: weight, "tier0_lending_reserve": 1.0 - weight}
    seed = {"tick_ms": t0, "reason": "seed", "gross_equity_usd": nav, "turnover_usd": 0.0, "cost_usd": 0.0}
    weights_json = {"before_weights_json": json.dumps(held), "after_weights_json": json.dumps(held)}
    pd.DataFrame([{**seed, **weights_json}]).to_parquet(fund_dir / "rebalances.parquet", index=False)
    pd.DataFrame(
        [{"tick_ms": t0, "equity_usd": nav, "net_equity_usd": nav, "tier0_lending_apr_pct": 5.0, "rebalance_cost_usd": 0.0}]
    ).to_parquet(fund_dir / "ticks.parquet", index=False)
    state = {
        "starting_capital_usd": nav, "gross_equity_usd": nav, "net_equity_usd": nav, "pre_perf_net_equity_usd": nav,
        "hwm_net_share_price": 1.0, "perf_fee_migrated_v2": True, "last_tick_ms": t0, "last_rebalance_ms": t0,
        "rebalances_count": 1, "actual_weights": held, "target_weights": {"tier0_lending_reserve": 1.0, sid: 0.0},
        "sleeve_allocations_usd": {name: nav * w for name, w in held.items()}, "last_sleeve_equities": {sid: 49_500.0},
        "sleeve_cum_pnl_usd": {}, "sleeve_pnl_backfill_v1": True, "sleeve_pnl_backfill_v2": True,
        "sleeve_pnl_backfill_v3": True, "cta_state": {},
    }
    (fund_dir / "state.json").write_text(json.dumps(state), encoding="utf-8")
    cfg = ap.AutopilotConfig(
        starting_capital_usd=nav, max_yield_stack_weight=0.0, target_hlp_reserve_weight=0.0, max_hlp_reserve_weight=0.0,
        rebalance_deadband_pct=15.0, rebalance_l1_deadband_pct=15.0, min_rebalance_interval_hours=24.0,
        dust_unwind_full_threshold_weight=0.05, target_weight_ewma_alpha=1.0,
    )
    states = []
    for hour in range(1, 7):
        book.append((t0 + hour * HOUR_MS, 49_500.0 * (1.0 - 0.02 * max(0, hour - 1))))
        write_book()
        res = ap.run_autopilot_tick(
            data_root=root, state_dir=fund_dir, cfg=cfg, now_ms=book[-1][0], daily_closes=_flat_closes()
        )
        states.append(res["state"])
    return states, t0


def test_tail_sweep_is_journaled_without_counting_as_a_rebalance(tmp_path: Path) -> None:
    root = tmp_path / "paper"
    states, t0 = _swept_fund(root)
    swept = next(i for i, st in enumerate(states) if st["risk_telemetry"]["tail_sweep_usd"] > 0.0)
    cost = states[swept]["cum_rebalance_cost_usd"]
    assert cost > 0.0

    log = pd.read_parquet(root / "hl_autopilot" / "rebalances.parquet")
    assert len(log) == 2
    row = log.iloc[-1]
    assert (row["tick_ms"], row["reason"], row["trigger_reason"]) == (
        t0 + (swept + 1) * HOUR_MS, "zero_target_tail_sweep", "tail_sweep",
    )
    assert row["cost_usd"] == pytest.approx(cost)
    assert json.loads(row["before_weights_json"])["xs_session_vol_paper"] > 0.0
    assert json.loads(row["after_weights_json"])["xs_session_vol_paper"] == 0.0
    assert row["gross_equity_usd"] == pytest.approx(sum(states[swept]["sleeve_allocations_usd"].values()), abs=0.02)

    # Neither the cooldown clock nor the counters move, and the cost is reconciled once.
    for st in states:
        assert (st["last_rebalance_ms"], st["rebalances_count"]) == (t0, 1)
        assert st["rebalance_cost_reconciliation_adj_usd"] == pytest.approx(0.0, abs=1e-6)

    # The swept book keeps losing money, the fund no longer does.
    payload = build_autopilot_attribution_payload(root, window="24h", now_ms=t0 + 6 * HOUR_MS)
    window = {s["sleeve"]: s.get("pnl_window_usd") for s in payload["sleeves"]}
    itd = states[-1]["sleeve_cum_pnl_usd"].get("xs_session_vol_paper", 0.0)
    assert window["xs_session_vol_paper"] == pytest.approx(itd, abs=0.5)
    assert payload["rebalance_reasons"] == {"other": 1}  # the seeded rebalance only
    churn = next(i for i in evaluate_system_invariants(root, now_ms=t0 + 6 * HOUR_MS)[0] if i["id"] == "INV-02")
    assert churn["evidence"]["rebalances_24h_count"] == 1
    assert churn["evidence"]["rebalance_cost_24h_usd"] == pytest.approx(cost, abs=0.01)


# ----------------------------------------------------------- Crisis-CTA metric and blocked reserve yield


def test_crisis_cta_metric_is_net_of_costs() -> None:
    b = _PromBuilder()
    cta = {"cum_pnl_usd": 146.0, "cum_cost_usd": -20.0, "cum_turnover_cost_usd": 50.0, "legacy_net_cost_usd": 0.0}
    state = {"cta_state": {**cta, "cum_collateral_yield_usd": 0.25}, "sleeve_allocations_usd": {"crisis_cta": 5_166.25}}
    collect_crisis_cta_row(b, SimpleNamespace(ap_st=state))  # type: ignore[arg-type]
    got = {m[1]: float(m[2]) for m in re.finditer(r'^(\w+)\{[^}]*strategy="crisis_cta"[^}]*\} (\S+)$', b.render(), re.M)}
    assert got["hl_strategy_net_pnl_usd"] == 166.25  # 146 + 70 funding + 0.25 collateral - 50 fees
    assert got["hl_strategy_costs_usd"] == 50.0
    assert got["hl_strategy_funding_pnl_usd"] == 70.0
    assert got["hl_strategy_net_return_pct"] == pytest.approx(166.25 / 5_000.0 * 100.0)


def _idle_book(tmp_path: Path, book: str, peg_bps: float) -> dict[str, Any]:
    """One tick, an hour later, of a flat book whose $40k is swept into Tier-0."""
    root = tmp_path / "paper"
    _reserve_inputs(root, observed_ms=NOW_MS - HOUR_MS, peg_bps=peg_bps)
    state_dir = root / f"hl_{book}_paper"
    if book == "spot_perp":
        cfg = spa.SpotPerpPaperConfig(hlp_reserve_share=0.0, max_hlp_reserve_share=0.0, enable_idle_hlp_sweep=False)

        def tick(at: int) -> dict[str, Any]:
            return spa.run_spot_perp_paper_tick(
                state_dir=state_dir, cfg=cfg, now_ms=at, markets=[], hlp_summary=(10.0, 1e8), boros_rates={}, data_root=root
            )
    elif book == "stat_arb":

        def tick(at: int) -> dict[str, Any]:
            return sa.run_stat_arb_paper_tick(state_dir=state_dir, now_ms=at, pairs=(), candle_closes={}, live_marks={})
    else:

        def tick(at: int) -> dict[str, Any]:
            return ma.run_micro_alpha_paper_tick(state_dir=state_dir, now_ms=at, snapshot={}, live_marks={})

    tick(NOW_MS - HOUR_MS)
    return tick(NOW_MS)["state"]


@pytest.mark.parametrize("book", ["micro_alpha", "stat_arb", "spot_perp"])
def test_idle_cash_earns_nothing_while_the_reserve_is_blocked(tmp_path: Path, book: str) -> None:
    healthy = _idle_book(tmp_path / "ok", book, 3.0)
    assert healthy["swept_treasury_usd"] > 0.0 and healthy["cum_idle_yield_usd"] > 0.0
    blocked = _idle_book(tmp_path / "off_peg", book, -120.0)
    assert blocked["cum_idle_yield_usd"] == 0.0
    assert blocked["equity_usd"] == blocked["starting_capital_usd"]


def test_spot_perp_hurdle_keeps_the_live_rate_while_the_reserve_is_blocked(tmp_path: Path) -> None:
    _reserve_inputs(tmp_path, observed_ms=NOW_MS - HOUR_MS, peg_bps=-120.0)
    assert spa._load_yield_benchmarks(tmp_path, spa.SpotPerpPaperConfig(tier0_lending_apr_pct=3.0))[0] == 5.91


@pytest.mark.parametrize(("peg_bps", "stack_apr"), [(10.0, 14.0), (-80.0, 5.0)])
def test_spot_perp_stack_benchmark_follows_the_scanned_peg(tmp_path: Path, peg_bps: float, stack_apr: float) -> None:
    stack = {"name": "HyperEVM Yield Stack", "net_deposit_apr_pct": 14.0, "liq_buffer_pct": 35.0}
    for name, doc in (
        ("hl_hyperevm_yield_stack", {"inputs": {}, "strategies": [stack]}),
        ("hl_hyperevm_defi", {"chain": {"usdt0_peg_discount_bps": peg_bps}}),
    ):
        (tmp_path / name).mkdir()
        (tmp_path / name / "snapshot.json").write_text(json.dumps(doc), encoding="utf-8")
    cfg = spa.SpotPerpPaperConfig(default_yield_stack_apr_pct=5.0)
    assert spa._load_yield_benchmarks(tmp_path, cfg)[1] == stack_apr


# --------------------------------------------------------------------- cross-DEX scan and GRVT tickers


def _quote(dex: str, coin: str, *, apr: float = 5.0, vol: float = 1e7) -> cds.DexMarketQuote:
    return cds.DexMarketQuote(
        dex=dex, coin=coin, raw_symbol=coin, mark_px=100.0, funding_rate_h=apr / 8_760.0 / 100.0,
        funding_apr_pct=apr, day_vol_usd=vol, oi_usd=1e7, spread_bps=1.0,
    )


def _scan(monkeypatch: pytest.MonkeyPatch, out: Path, venues: dict[str, Any]) -> Result:
    monkeypatch.setattr(cds, "fetch_hyperliquid_quotes", lambda _c: {"SOL": _quote("hyperliquid", "SOL")})
    for name in ("lighter", "extended", "dydx", "paradex"):

        def fetch(_c: Any, name: str = name) -> Any:
            if name not in venues:
                raise RuntimeError("HTTP 503")
            return venues[name]

        monkeypatch.setattr(cds, f"fetch_{name}_quotes", fetch)
    return CliRunner().invoke(scan_script.app, ["--no-l2-depth", "--output-dir", str(out)])


def test_cross_dex_scan_fails_when_every_venue_failed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    parquet = tmp_path / "opportunities.parquet"
    assert _scan(monkeypatch, tmp_path, {"lighter": {"SOL": _quote("lighter", "SOL", apr=40.0)}}).exit_code == 0
    assert len(pd.read_parquet(parquet)) == 1
    # Down (an error or no quotes at all): the job fails and the last good scan stays.
    before = (parquet.read_bytes(), (tmp_path / "report.md").read_text(encoding="utf-8"))
    for down in ({}, {"lighter": {}}):
        assert _scan(monkeypatch, tmp_path, down).exit_code == 1
        assert (parquet.read_bytes(), (tmp_path / "report.md").read_text(encoding="utf-8")) == before
    # The venues answered and no pair passed the volume filter: yesterday's pairs do not stay on the page.
    assert _scan(monkeypatch, tmp_path, {"lighter": {"SOL": _quote("lighter", "SOL", vol=1e3)}}).exit_code == 0
    assert pd.read_parquet(parquet).empty


def test_live_arb_asks_grvt_for_the_coins_that_matter_on_hyperliquid(monkeypatch: pytest.MonkeyPatch) -> None:
    hl = {c: _quote("hyperliquid", c, vol=v) for c, v in (("AAVE", 1e6), ("ZEC", 9e8), ("SOL", 5e8))}
    hl["ZRO"] = _quote("hyperliquid", "ZRO", apr=-60.0, vol=1e5)
    asked: list[Any] = []

    def grvt(_c: Any, hl_coins: Any = None) -> dict[str, cds.DexMarketQuote]:
        asked.append(hl_coins)
        return {}

    monkeypatch.setattr(cds, "fetch_grvt_quotes", grvt)
    svc = LiveDeskService()
    try:
        svc._venue_fetchers()["grvt"](None)  # type: ignore[arg-type]
        svc._venue_cache["hyperliquid"] = (0.0, hl)
        svc._venue_fetchers()["grvt"](None)  # type: ignore[arg-type]
    finally:
        svc.close()
    assert asked == [None, ["ZRO", "ZEC", "SOL", "AAVE"]]


def test_ticker_order_never_drops_a_held_coin() -> None:
    hl = {f"C{i:03d}": _quote("hyperliquid", f"C{i:03d}", vol=1e9 - i) for i in range(100)}
    assert ticker_order(hl, held=["C099", "GONE"])[:3] == ["C099", "C000", "C001"]


# ------------------------------------------------------------------------- on-chain liquidation walls


def _onchain_tick(state_dir: Path, minute: int, coins: list[str], *, failed: int) -> dict[str, Any]:
    clusters = [
        liq.CoinLiquidationCluster(
            coin=coin, mark_px=100.0, whales_count=3, total_0_10_usd=9e6, long_liq_0_2_usd=9e6,
            long_liq_2_5_usd=0.0, long_liq_5_10_usd=0.0, short_liq_0_2_usd=0.0, short_liq_2_5_usd=0.0,
            short_liq_5_10_usd=0.0, nearest_long_liq_px=99.0, nearest_long_dist_pct=1.0, nearest_short_liq_px=None,
            nearest_short_dist_pct=None, cascade_bias="downside_cascade",
        )
        for coin in coins
    ]
    health = evm.HyperEVMChainHealth(
        chain_id=999, block_number=1, gas_price_gwei=0.1, rpc_latency_ms=1.0, l1_block_number=1, usdt0_per_usdc=1.0,
        usdt0_peg_discount_bps=0.0, stable_peg_source="test",
    )
    return oea.run_onchain_event_tick(
        state_dir=state_dir,
        now_ms=NOW_MS + minute * 60_000,
        liq_snap=liq.LiquidationAndFundingAlphaSnapshot(1, 10, 5, 2, clusters, [], whales_failed=failed),
        evm_snap=evm.HyperEVMDefiSnapshot(
            observed_at_ms=1, chain=health, l1_read_oracles=[], evm_arb=[], spot_perp_basis=[], vaults=[], extreme_funding=[]
        ),
        hlp_child_states=[],
        hlp_tvl_usd=1.5e8,
        mark_prices={"BTC": 100.0},
        perps_raw={"BTC": {"mark_px": 100.0, "mid_px": 102.0, "oracle_px": 100.0, "day_vol_usd": 5e9}},
    )


def test_incomplete_whale_scan_keeps_the_last_walls_for_an_hour(tmp_path: Path) -> None:
    def walls(minute: int, coins: list[str], failed: int) -> list[str]:
        _onchain_tick(tmp_path, minute, coins, failed=failed)
        published = json.loads((tmp_path / "latest_snapshot.json").read_text(encoding="utf-8"))
        assert published["ts_ms"] == NOW_MS + minute * 60_000  # H6 for the circuit breaker stays fresh
        return [r["coin"] for r in published["h2_events"]]

    assert walls(0, ["BTC"], 0) == ["BTC"]
    assert walls(15, [], 3) == ["BTC"]
    assert walls(30, ["SOL"], 10) == ["BTC"]
    assert len(pd.read_parquet(tmp_path / "h2_liq_events.parquet")) == 1  # carried walls are not new events
    assert walls(45, [], 2) == []  # 20% is still a complete scan
    assert walls(60, ["BTC"], 0) == ["BTC"]
    assert walls(125, ["SOL"], 5) == ["SOL"]  # the last walls are 65 minutes old


def test_h6_report_row_has_a_unit_at_both_numbers(tmp_path: Path) -> None:
    text = oea.format_onchain_events_telegram_rich_html(_onchain_tick(tmp_path, 0, [], failed=0))
    cell = re.search(r"Mid–Mark ([^<]*)Mark–Orc <b>([^<]*)</b>", text)
    assert cell and cell[1].endswith("б.п. · ") and cell[2].endswith("б.п.")
    _coin, line = _describe_h6_row("BTC (BOOK_STRESS)", re.sub(r"<[^>]+>", "", cell[0]))
    assert "**+2%**" in line


# ------------------------------------------------------------------------------- live MM session timeout


@pytest.mark.parametrize(("raw", "session_sec"), [(None, 600), ("", 600), ("1200", 1200)])
def test_mm_session_timeout_follows_the_session_length(
    monkeypatch: pytest.MonkeyPatch, raw: str | None, session_sec: int
) -> None:
    monkeypatch.delenv("HL_MM_TESTNET_SESSION_SEC", raising=False)
    if raw is not None:
        monkeypatch.setenv("HL_MM_TESTNET_SESSION_SEC", raw)
    job = next(j for j in build_job_specs() if j.name == "mm_testnet_live")
    cmd = job.build_command(ROOT, Path("/d"), False)
    assert cmd[cmd.index("--duration-sec") + 1] == str(session_sec)
    assert job.timeout_s == session_sec + 180


# --------------------------------------------------------------------------------- AI Arena episodes


def test_repeated_portfolio_run_keeps_the_packet_the_models_answered(tmp_path: Path) -> None:
    now_ms = 1_765_021_600_000
    market = {"closes": {"BTC": [100.0] * 75}, "mids": {"BTC": 100.0}, "funding": {}}
    write_json_atomic(
        tmp_path / "hl_autopilot" / "state.json",
        {"net_equity_usd": 250_000.0, "actual_weights": {"tier0_lending_reserve": 1.0}},
    )
    arms = list(cohort_arms(load_portfolio_specs(ROOT / "config"), AI_ARENA_COHORT).values())[:2]
    run_portfolio_ticks(tmp_path, ap.AutopilotConfig(), market, arms, now_ms=now_ms)
    [episode] = (tmp_path / "hl_ai_council" / "episodes").rglob("*.json")
    doc = json.loads(episode.read_text(encoding="utf-8"))
    packet = FundStatePacket.model_validate(doc["packet"])

    # The council replaces the packet at :48 with the one it sends to the models; the job repeats at :55.
    asked = packet.model_copy(update={"packet_hash": "asked-at-48"})
    assert record_episode_snapshot(tmp_path, asked, ts_ms=now_ms) == episode
    run_portfolio_ticks(tmp_path, ap.AutopilotConfig(), market, arms, now_ms=now_ms)
    assert json.loads(episode.read_text(encoding="utf-8"))["packet"]["packet_hash"] == "asked-at-48"


# ---------------------------------------------------------- Aster funding interval, Binance open interest


def _aster(funding_info: httpx.Response) -> cds.DexMarketQuote:
    def handler(req: httpx.Request) -> httpx.Response:
        path = req.url.path
        if path.endswith("premiumIndex"):
            return httpx.Response(200, json=[{"symbol": "SOLUSDT", "markPrice": "100", "lastFundingRate": "0.001"}])
        if path.endswith("fundingInfo"):
            return funding_info
        if path.endswith("24hr"):
            return httpx.Response(200, json=[{"symbol": "SOLUSDT", "quoteVolume": "50000000"}])
        if path.endswith("openInterest"):
            return httpx.Response(200, json={"openInterest": "1000000"})
        return httpx.Response(200, json=[])

    cds._ASTER_FUNDING_INFO_CACHE.clear()
    cds._ASTER_OI_CACHE.clear()
    return cds.fetch_aster_quotes(httpx.Client(transport=httpx.MockTransport(handler)))["SOL"]


def test_aster_without_funding_info_is_not_a_verified_8h(tmp_path: Path) -> None:
    known = _aster(httpx.Response(200, json=[{"symbol": "SOLUSDT", "fundingIntervalHours": 4}]))
    assert (known.funding_interval_h, known.interval_verified, known.oi_missing) == (4.0, True, False)
    default = _aster(httpx.Response(200, json=[]))  # not listed: the venue's default, not a guess
    assert (default.funding_interval_h, default.interval_verified) == (8.0, True)
    failed = _aster(httpx.Response(429))
    assert (failed.funding_interval_h, failed.interval_verified, failed.oi_missing) == (8.0, False, False)

    # A guessed interval opens no pair and leaves no APR in the history that later gates read.
    quote = _q("aster", 0.0, raw="SOLUSDT")
    assert _aster_entry(tmp_path / "known", None, quote)[0]
    clips, res = _aster_entry(tmp_path / "guessed", None, replace(quote, interval_verified=False))
    assert clips == [] and res["state"]["ewma_apr_by_key"] == {}

    # A held 4h pair keeps its interval through the failure: same coupon, same APR.
    held = {"SOL": {"other_dex": "aster", "other_funding_interval_hours": 4.0}}
    kept = with_held_intervals({"SOL": failed}, held, "aster")["SOL"]
    assert (kept.funding_interval_h, kept.funding_apr_pct) == (4.0, pytest.approx(known.funding_apr_pct))
    assert kept.funding_rate_h == pytest.approx(known.funding_rate_h)
    assert with_held_intervals({"SOL": failed}, {"SOL": {**held["SOL"], "other_dex": "grvt"}}, "aster")["SOL"] == failed


def _binance_entry(state_dir: Path, client: httpx.Client | None, quote: cds.DexMarketQuote) -> tuple[list[float], dict[str, Any]]:
    cfg = cdx.CexDexPaperConfig(
        entry_apr_pct=22.0, min_other_oi_usd=2_000_000.0, min_streak_spacing_hours=0.85, min_tick_interval_ms=1_200_000,
        idle_cash_lending_apr_pct=6.0,
    )
    clips: list[float] = []
    state: dict[str, Any] = {}
    for hour in range(6):
        res = cdx.run_cex_dex_paper_tick(
            client, state_dir=state_dir, cfg=cfg, now_ms=WED + hour * HOUR_MS,
            hl_quotes={"SOL": _q("hyperliquid", 120.0)}, cex_quotes_by_venue={"binance": {"SOL": quote}},
            usdt_usdc_fx=1.0, book_fetcher=lambda *_: _deep(),
        )
        state = res["state"]
        clips += [t["notional_usd"] for t in res["trades_this_tick"] if t["action"] == "OPEN"]
    return clips, state


def test_cex_dex_unknown_binance_open_interest_is_read_or_refused(tmp_path: Path) -> None:
    def client(open_interest: str | None) -> httpx.Client:
        def handler(req: httpx.Request) -> httpx.Response:
            assert req.url.path.endswith("/openInterest") and req.url.params["symbol"] == "SOLUSDT"
            return httpx.Response(503) if open_interest is None else httpx.Response(200, json={"openInterest": open_interest})

        return httpx.Client(transport=httpx.MockTransport(handler))

    known = _q("binance", 0.0, raw="SOLUSDT", funding_interval_h=8.0)
    assert _binance_entry(tmp_path / "known", None, known)[0]
    quote = replace(known, oi_usd=0.0, oi_missing=True)
    for name, http, detail in (
        ("no_client", None, "other_oi_unknown"),
        ("down", client(None), "other_oi_unknown"),
        ("small", client("5000"), "min_other_oi_usd:500000<2000000"),
    ):
        clips, state = _binance_entry(tmp_path / name, http, quote)
        assert clips == [], name
        assert state["recent_gate_rejections"][-1]["detail"] == detail
    assert _binance_entry(tmp_path / "read", client("30000"), quote)[0] == _binance_entry(tmp_path / "again", None, known)[0]
