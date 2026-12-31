"""Contract: the keys that modules of another package read are in the documents their writers really make.

A reader asks for a key with ``.get(...)`` and gets ``None`` when the writer renames it: no error, a zero on a page or a
gate that never opens. Tests of the reader do not notice, because they hand it a document the test wrote, and a golden
snapshot of the writer is simply regenerated. Here every document comes from a run of its writer in this very test, and
``NEEDS`` lists what others take from it.

When this test fails, the writer no longer has the key: rename it in the named reader too. When a new module starts to
read a document of another package, add a row. A row whose reader stopped asking for the key fails as well.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import fields, replace
from functools import cache, cached_property
import importlib.util
import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from hl_quant.autopilot.portfolios.runner import write_tick_snapshot
from hl_quant.autopilot.portfolios.spec import primary_policy
from hl_quant.autopilot.reserve_guard import QUOTE_FILE
from hl_quant.autopilot.tick import run_autopilot_tick
from hl_quant.common.io import write_json_atomic
from hl_quant.common.parquet import read_parquet_file
from hl_quant.domain.positions import PositionSchema, position_rows, position_schema
from hl_quant.hl_post_trade_attribution import compute_post_trade_attribution
from tests.invariants import carry_golden
from tests.test_audit_dec24_allocator import CFG as LIVE_FLAGS, Feeds as StackFeeds
from tests.writer_documents import read_document, replay_book, session_vol_book

ROOT = Path(__file__).resolve().parents[2]
HOUR_MS = 3_600_000
DAY_MS = 24 * HOUR_MS
NOW_MS = 20_500 * DAY_MS + 8 * HOUR_MS

FUND, FUND_TICKS, SNAPSHOT = "hl_autopilot/state.json", "hl_autopilot/ticks.parquet", "hl_autopilot/tick_snapshot.json"
STACK, MM, REPORT = "hl_hyperevm_yield_stack/snapshot.json", "hl_mm_paper_queue/summary.json", "hl_testnet_attribution/attribution.json"
CEX_DEX, CROSS_DEX, SPOT_PERP = "hl_cex_dex_paper/state.json", "hl_cross_dex_paper/state.json", "hl_spot_perp_paper/state.json"
HIP3, STAT_ARB, MICRO = "hl_hip3_paper/state.json", "hl_stat_arb_paper/state.json", "hl_micro_alpha_paper/state.json"
XS, XS_TICKS, XS_TRADES = (f"hl_xs_session_vol_paper/{name}" for name in ("state.json", "ticks.parquet", "trades.parquet"))

# ``(document, key, module that reads it)``. ``*`` stands for any row of a map or a list.
NEEDS: tuple[tuple[str, str, str], ...] = (
    (FUND, "sleeve_allocations_usd", "portfolio.open_leg_pnl"),
    (FUND, "last_sleeve_equities", "portfolio.open_leg_pnl"),
    (FUND, "last_sleeve_idle_yield_usd", "portfolio.open_leg_pnl"),
    (FUND, "xs_valuation_marks", "telemetry.live_fund_nav"),
    (FUND, "net_equity_usd", "hl_portfolio_compare"),
    (FUND, "actual_weights", "autopilot.ai_council.packet"),
    (FUND, "sleeve_cum_pnl_usd", "analytics.payback.fund"),
    (FUND, "yield_stack_held_mix", "portfolio.yield_lot_pnl"),
    (FUND, "yield_stack_held_lots.*.instrument", "portfolio.yield_lot_pnl"),
    (FUND, "yield_stack_held_lots", "apps.issuer_watch"),
    (FUND, "risk_telemetry.yield_stack_mix.held_fractions", "portfolio.yield_lot_pnl"),
    (FUND, "risk_telemetry.yield_stack_mix.period_return_pct", "portfolio.yield_lot_pnl"),
    (FUND, "risk_telemetry.yield_stack_mix.switch_cost_usd", "portfolio.yield_lot_pnl"),
    (FUND, "risk_telemetry.reserve_guard.blocked", "diagnostics.telemetry.lookthrough"),
    (FUND, "risk_telemetry.tier0_lending_apr_pct", "diagnostics.telemetry.lookthrough"),
    (FUND, "risk_telemetry.hlp_lockup_remaining_hours", "autopilot.ai_council.packet"),
    (FUND, "risk_telemetry.loss_budget.mode", "autopilot.ai_council.packet"),
    (FUND_TICKS, "sleeve_pnl_json", "diagnostics.window_pnl"),
    (FUND_TICKS, "tier0_lending_apr_pct", "diagnostics.window_pnl"),
    (FUND_TICKS, "yield_stack_pnl_usd", "portfolio.yield_lot_pnl"),
    (SNAPSHOT, "market.closes", "autopilot.tick_inputs"),
    (SNAPSHOT, "market.mids", "autopilot.tick_inputs"),
    (SNAPSHOT, "market.funding", "autopilot.tick_inputs"),
    (SNAPSHOT, "market.btc_dvol", "autopilot.ai_council.worker"),
    (STACK, "inputs.pendle_pt_marks.*.maturity_ms", "portfolio.yield_stack_feed"),
    (STACK, "inputs.pendle_pt_marks", "apps.issuer_watch"),
    (STACK, "inputs.observed_at_ms", "autopilot.reserve_guard"),
    (STACK, "strategies.*.net_deposit_apr_pct", "portfolio.yield_stack_mix"),
    (STACK, "strategies.*.issuer_group", "autopilot.sleeve_metrics"),
    (MM, "btc_dvol", "autopilot.tick_inputs"),
    (MM, "observed_at_ms", "autopilot.tick_inputs"),
    (MM, "summaries.*.tkan_alpha_ic", "diagnostics.mm"),
    (REPORT, "real_alo_fill_rate_pct", "analytics.payback.go_live_gate"),
    (REPORT, "windowed_attribution.7d.paper_fees_bps", "diagnostics.reconciliation"),
    (REPORT, "windowed_attribution.7d.paper_funding_bps", "diagnostics.reconciliation"),
    (CEX_DEX, "cum_basis_mtm_usd", "domain.sleeve_pnl"),
    (CROSS_DEX, "cum_basis_mtm_usd", "domain.sleeve_pnl"),
    (SPOT_PERP, "cum_basis_mtm_usd", "domain.sleeve_pnl"),
    (HIP3, "cum_basis_mtm_usd", "domain.sleeve_pnl"),
    (STAT_ARB, "cum_pair_pnl_usd", "domain.sleeve_pnl"),
    (STAT_ARB, "ex_ante_beta_btc", "diagnostics.telemetry.lookthrough"),
    (MICRO, "cum_settlement_capture_usd", "domain.sleeve_pnl"),
    (MICRO, "cum_bounce_pnl_usd", "domain.sleeve_pnl"),
    (XS, "cum_price_pnl_usd", "domain.sleeve_pnl"),
    (XS, "net_btc_beta", "diagnostics.telemetry.lookthrough"),
    (XS, "dvol_guard.btc_dvol", "autopilot.tick_inputs"),
    (XS, "dvol_guard.observed_at_ms", "autopilot.tick_inputs"),
    (XS, "positions.*.last_mark_px", "portfolio.open_leg_pnl"),
    (XS_TICKS, "tick_funding_usd", "execution.paper_window"),
    (XS_TICKS, "tick_costs_usd", "execution.paper_window"),
    (XS_TRADES, "entry_fee_usd", "execution.paper_window"),
    (XS_TRADES, "exit_fee_usd", "execution.paper_window"),
)

# A recorded tick that opens the book: it leaves positions and starts without a state. The state of an earlier tick would
# bring its old keys along and hide a rename.
BOOK_TICKS = {
    CEX_DEX: ("run_cex_dex_paper_tick__19", "cx_cap/state.json"),
    CROSS_DEX: ("run_cross_dex_paper_tick__21", "cd_multi/state.json"),
    SPOT_PERP: ("run_spot_perp_paper_tick__01", "core/state.json"),
    HIP3: ("run_hip3_paper_tick__01", "hip3_unblock/state.json"),
    STAT_ARB: ("run_stat_arb_paper_tick__10", "paper/hl_stat_arb_paper/state.json"),
    MICRO: ("run_micro_alpha_paper_tick__02", MICRO),
    MM: ("run_mm_paper_queue_tick__13", MM),
}


def _live_fund(data_root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Two hourly ticks of the live fund as its job runs them: its own policy, a priced market, a healthy reserve.

    The Yield Stack is what the scanner publishes from a Pendle feed, the XS book runs a minute before the fund.
    """

    def exchange(request: httpx.Request) -> httpx.Response:
        candles = [
            {"t": NOW_MS - d * DAY_MS, "T": NOW_MS - (d - 1) * DAY_MS - 1, "o": "100", "h": "100", "l": "100", "c": str(200 - d), "v": "1"}
            for d in range(80, 0, -1)
        ]
        return httpx.Response(200, json={"candleSnapshot": candles, "allMids": {"BTC": "200"}}.get(json.loads(request.content)["type"], []))

    cfg = replace(LIVE_FLAGS, cta_universe=("BTC",), enable_cta_hip3_equities=False, enable_cta_regime_gate=True)
    for at in (NOW_MS - HOUR_MS, NOW_MS):
        write_json_atomic(data_root / STACK, StackFeeds().scan(at - 60_000, monkeypatch))
        write_json_atomic(data_root / QUOTE_FILE, {"observed_ms": at, "deviation_bps": 2.0})
        write_json_atomic(data_root / "hl_hyperevm_defi/snapshot.json", {"observed_at_ms": at})
        session_vol_book(data_root, now_ms=at - 60_000)
        market: dict[str, Any] = {}
        with httpx.Client(transport=httpx.MockTransport(exchange)) as client:
            state = run_autopilot_tick(
                client, data_root=data_root, cfg=cfg, now_ms=at, risk_policy=primary_policy(ROOT / "config"), market_snapshot=market
            )["state"]
        write_tick_snapshot(data_root, ts_ms=state["last_tick_ms"], market=market, cfg=cfg)


class Documents:
    """The documents of ``NEEDS``, each made by its writer once, when a test first asks for it."""

    def __init__(self, root: Path) -> None:
        self.root = root

    @cached_property
    def fund_dir(self) -> Path:
        """The files of the live fund, its scanner and its XS book."""
        with pytest.MonkeyPatch.context() as monkeypatch:
            _live_fund(self.root / "fund", monkeypatch)
        return self.root / "fund"

    @cache  # noqa: B019 - one instance per module
    def read(self, name: str) -> dict[str, Any]:
        """The document; a parquet file as ``column -> values``."""
        if name in BOOK_TICKS:
            scenario, rel = BOOK_TICKS[name]
            recorded = carry_golden.load_scenario(carry_golden.INPUTS_DIR / f"{scenario}.json")
            assert rel not in recorded["files"], f"{scenario} starts from an earlier {rel}"
            return read_document(replay_book(scenario, self.root / scenario) / rel)
        if name == REPORT:
            report = compute_post_trade_attribution({"observed_at_ms": NOW_MS}, paper_dir=(self.fund_dir / XS).parent)
            return json.loads(json.dumps(report.to_dict()))
        path = self.fund_dir / name
        return read_document(path) if path.suffix == ".json" else {str(c): col for c, col in read_parquet_file(path).items()}


@pytest.fixture(scope="module")
def documents(tmp_path_factory: pytest.TempPathFactory) -> Documents:
    return Documents(tmp_path_factory.mktemp("documents"))


def _has(node: Any, path: list[str]) -> bool:
    if not path:
        return True
    if path[0] == "*":
        rows = node.values() if isinstance(node, Mapping) else node if isinstance(node, list) else ()
        return any(_has(row, path[1:]) for row in rows)
    return isinstance(node, Mapping) and path[0] in node and _has(node[path[0]], path[1:])


@pytest.mark.parametrize(("document", "key", "reader"), NEEDS, ids=[f"{d}:{k}<-{r}" for d, k, r in NEEDS])
def test_writer_has_the_key_another_module_reads(documents: Documents, document: str, key: str, reader: str) -> None:
    assert _has(documents.read(document), key.split(".")), (
        f"the writer of {document} no longer writes {key!r}, and hl_quant.{reader} reads it: rename the key there too"
    )
    spec = importlib.util.find_spec(f"hl_quant.{reader}")
    assert spec is not None and spec.origin is not None, f"hl_quant.{reader} is gone: name the module that reads {key!r} now"
    assert f'"{key.rsplit(".", 1)[-1]}"' in Path(spec.origin).read_text(encoding="utf-8"), (
        f"hl_quant.{reader} does not read {key!r} any more: delete the row or name the module that does"
    )


def _schema_keys(schema: PositionSchema) -> Iterator[str]:
    yield from schema.coins
    yield from (value for f in fields(schema) if isinstance(value := getattr(schema, f.name), str))


# A Micro-Alpha bounce row is complete only once its order is filled, and no recorded tick gets there from an empty book.
@pytest.mark.parametrize("document", [name for name in BOOK_TICKS if name not in (MM, MICRO)] + [XS])
def test_position_schema_names_the_keys_of_the_real_rows(documents: Documents, document: str) -> None:
    """``fixtures/position_contract/books.json`` is written by hand; here the rows come from the books."""
    book = document.split("/")[0].removeprefix("hl_")
    rows = position_rows(book, documents.read(document))
    assert rows, f"the recorded tick of {book} leaves no position"
    missing = set(_schema_keys(position_schema(book))) - {key for row in rows for key in row}
    assert not missing, f"{book}: the schema in domain/positions.py names keys its writer does not write: {sorted(missing)}"
