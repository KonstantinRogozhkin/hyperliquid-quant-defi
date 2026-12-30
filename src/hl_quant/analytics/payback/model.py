"""The loaded inputs of the payback report and what each book adds to it."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from types import MappingProxyType
from typing import Any, NamedTuple

import pandas as pd

from hl_quant.common.io import read_json_safe
from hl_quant.common.parquet import read_parquet_cached
from hl_quant.common.portfolio_store import portfolio_store
from hl_quant.portfolio.fund_positions import SleeveBook

Row = dict[str, Any]


@dataclass(frozen=True, slots=True)
class PaybackReaders:
    """Reads of packages that themselves import ``analytics``; ``hl_quant.hl_payback`` binds them.

    Each one is called only where the report needs it, so an empty data root loads none of those packages.
    """

    normalize_fund_state: Callable[..., Any]
    tier0_apr_pct: Callable[[Path], float]
    local_funding_apr: Callable[[Path], dict[str, float]]
    tick_market: Callable[[Path, int], dict[str, Any] | None]
    yield_stack_exit_cost_bps: Callable[[], float]
    is_allocatable_yield_stack_row: Callable[[dict[str, Any]], bool]
    live_reconciliation_bridge: Callable[[Path], dict[str, Any]]


class BookFiles(NamedTuple):
    state: dict[str, Any] | None
    ticks: pd.DataFrame | None


@dataclass(frozen=True, slots=True)
class PaybackInputs:
    """States (the overview's copy first, else the file) and tick ledgers of the books, read once per report."""

    data_root: Path
    now: datetime
    now_ms: int
    overview: dict[str, Any]
    readers: PaybackReaders
    fund: BookFiles
    spot_perp: BookFiles
    cross_dex: BookFiles
    hip3: BookFiles
    cex_dex: BookFiles
    stat_arb: BookFiles
    metamodel: BookFiles
    metamodel_overview: dict[str, Any] | None
    testnet_attribution: dict[str, Any] | None
    testnet_risk: dict[str, Any] | None
    testnet_hwm: dict[str, Any]
    testnet_audit_recent: list[Any]
    testnet_fills: pd.DataFrame | None

    @property
    def testnet_per_coin(self) -> list[Any]:
        tn_attr = self.testnet_attribution
        return (tn_attr or {})["per_coin"] if isinstance((tn_attr or {}).get("per_coin"), list) else []

    def tier0_apr_pct(self) -> float:
        return self.readers.tier0_apr_pct(self.data_root)


def load_payback_inputs(
    data_root: Path, overview: dict[str, Any], *, now: datetime, readers: PaybackReaders
) -> PaybackInputs:
    ov = overview

    def _state(key: str, folder: str, filename: str = "state.json") -> dict[str, Any] | None:
        return ov[key] if isinstance(ov.get(key), dict) else read_json_safe(data_root / folder / filename)

    def _ticks(folder: str, filename: str = "ticks.parquet") -> pd.DataFrame | None:
        return read_parquet_cached(data_root / folder / filename)

    fund_state = ov.get("autopilot")
    if not isinstance(fund_state, dict):
        fund_state = readers.normalize_fund_state(
            read_json_safe(portfolio_store(data_root).state),
            ticks_path=portfolio_store(data_root).ticks,
        )
    return PaybackInputs(
        data_root=data_root,
        now=now,
        now_ms=int(now.timestamp() * 1000),
        overview=ov,
        readers=readers,
        fund=BookFiles(fund_state, read_parquet_cached(portfolio_store(data_root).ticks)),
        spot_perp=BookFiles(_state("spot_perp_paper", "hl_spot_perp_paper"), _ticks("hl_spot_perp_paper")),
        cross_dex=BookFiles(_state("cross_dex_paper", "hl_cross_dex_paper"), _ticks("hl_cross_dex_paper")),
        hip3=BookFiles(_state("hip3_paper", "hl_hip3_paper"), _ticks("hl_hip3_paper")),
        cex_dex=BookFiles(_state("cex_dex_paper", "hl_cex_dex_paper"), _ticks("hl_cex_dex_paper")),
        stat_arb=BookFiles(_state("stat_arb_paper", "hl_stat_arb_paper"), _ticks("hl_stat_arb_paper")),
        metamodel=BookFiles(read_json_safe(data_root / "hl_metamodel" / "state.json") or {}, _ticks("hl_metamodel")),
        metamodel_overview=ov["paper"] if isinstance(ov.get("paper"), dict) else None,
        testnet_attribution=_state("attribution", "hl_testnet_attribution", "attribution.json"),
        testnet_risk=_state("testnet_risk", "hl_testnet_risk", "latest.json"),
        testnet_hwm=read_json_safe(data_root / "hl_testnet_hwm.json") or {},
        testnet_audit_recent=ov["testnet_audit_recent"] if isinstance(ov.get("testnet_audit_recent"), list) else [],
        testnet_fills=_ticks("hl_testnet_attribution", "fills.parquet"),
    )


class SleeveTotals(NamedTuple):
    """One book's totals in its own dollars; the fund takes its share of them."""

    equity_usd: float
    days: float
    daily_usd: float
    earned_carry_usd: float
    costs_usd: float
    open_entry_costs_usd: float
    exit_cost_usd: float
    active_notional_usd: float
    reserve_notional_usd: float
    open_count: int
    rotation_per_day_usd: float


@dataclass(frozen=True, slots=True)
class BookReport:
    """One paper book in the report, in its own dollars.

    ``deals`` are its rows of ``open_positions`` and ``book`` is the same book for ``fund_positions``.
    ``rotation_fees_daily_usd`` is what the churn detector shows: unlike ``totals.rotation_per_day_usd`` it is also
    known before the ledger has two ticks. ``pairs_daily_usd`` is the income of a carry book's open pairs alone.
    """

    tag: str
    card: Row
    deals: list[Row]
    totals: SleeveTotals
    rotation_fees_daily_usd: float
    book: SleeveBook
    pairs_daily_usd: float = 0.0


class CardBooks(NamedTuple):
    """Books with a card of their own, in report order; CEX×DEX and Stat-Arb are absent until their first tick."""

    spot_perp: BookReport
    cross_dex: BookReport
    hip3: BookReport
    cex_dex: BookReport | None
    stat_arb: BookReport | None
    metamodel: BookReport

    def present(self) -> list[BookReport]:
        return [report for report in self if report is not None]

    def by_sleeve(self) -> dict[str, BookReport]:
        return {str(report.card["strategy_id"]): report for report in self.present()}


class CexDexPace(NamedTuple):
    """Daily income of the CEX×DEX book: its open pairs now, its reserve, and the observed average when known."""

    pairs_daily_usd: float = 0.0
    reserve_daily_usd: float = 0.0
    average_usd: float | None = None
    projected_by_coin: Mapping[str, float] = MappingProxyType({})


class OtherSleeves(NamedTuple):
    """Paper sleeves without a card of their own: only the fund's share of them shows in the report."""

    totals: dict[str, SleeveTotals]
    books: dict[str, SleeveBook]
    price_pnl_usd: dict[str, float]
