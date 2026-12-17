"""One place for the on-disk layout of every fund portfolio.

The fund has one primary portfolio (the live Autopilot, ``<data_root>/hl_autopilot``) and any number of
virtual portfolios from ``config/portfolios`` (``<data_root>/hl_portfolios/<id>``). Every portfolio keeps
the same files: ``state.json``, ``ticks.parquet``, ``rebalances.parquet``, ``risk_watch.json`` and so on.
Readers ask :func:`portfolio_store` for a portfolio's files instead of joining directory literals, so a
reader written for the primary works for every portfolio.

A cohort of virtual portfolios (the forward trial of Autopilot risk profiles) keeps one summary file next to
the portfolio directories: :func:`cohort_summary_path`.

Stdlib only: the API, telemetry and diagnostics layers import it.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
from typing import Any

from hl_quant.common.io import read_json_safe

PRIMARY_ID = "autopilot"
PRIMARY_DIR = "hl_autopilot"
PORTFOLIOS_DIR = "hl_portfolios"
# Prefix of a virtual portfolio's row id on the compare page and in the API (``pf_<id>``).
VIRTUAL_PREFIX = "pf_"
_ID = re.compile(r"^[a-z][a-z0-9_]{1,39}$")


def is_portfolio_id(value: str) -> bool:
    """True for a well-formed portfolio id (safe to use as a directory name under ``hl_portfolios``)."""
    return bool(_ID.match(value))


@dataclass(frozen=True)
class PortfolioStore:
    """The files of one fund portfolio. Paths only; nothing is read until a ``read_*`` call."""

    portfolio_id: str
    root: Path

    @property
    def is_primary(self) -> bool:
        return self.portfolio_id == PRIMARY_ID

    @property
    def row_id(self) -> str:
        """Id of the portfolio's row in ``/api/v1/portfolios``: ``autopilot`` or ``pf_<id>``."""
        return self.portfolio_id if self.is_primary else VIRTUAL_PREFIX + self.portfolio_id

    @property
    def state(self) -> Path:
        return self.root / "state.json"

    @property
    def ticks(self) -> Path:
        return self.root / "ticks.parquet"

    @property
    def rebalances(self) -> Path:
        return self.root / "rebalances.parquet"

    @property
    def risk_watch(self) -> Path:
        return self.root / "risk_watch.json"

    @property
    def netting_snapshot(self) -> Path:
        return self.root / "netting_snapshot.json"

    @property
    def tick_snapshot(self) -> Path:
        """The primary fund tick's market snapshot and config, which the fund-portfolio job ticks on."""
        return self.root / "tick_snapshot.json"

    @property
    def performance(self) -> Path:
        """Leaderboard row and daily curve of a virtual portfolio, written by the worker after its tick."""
        return self.root / "performance.json"

    @property
    def report(self) -> Path:
        return self.root / "report.md"

    @property
    def cost_stress(self) -> Path:
        """Child-book costs at the portfolio's holdings, accumulated by the worker for the 2x cost stress."""
        return self.root / "cost_stress.json"

    def read_state(self) -> dict[str, Any] | None:
        doc = read_json_safe(self.state)
        return doc if isinstance(doc, dict) else None


def portfolio_store(data_root: Path | str, portfolio_id: str = PRIMARY_ID) -> PortfolioStore:
    """Files of the primary fund (default) or of the virtual portfolio ``portfolio_id``.

    Raises ``ValueError`` for an id that is not a valid portfolio id, so a request parameter can never
    become a path outside ``hl_portfolios``.
    """
    root = Path(data_root)
    if portfolio_id == PRIMARY_ID:
        return PortfolioStore(PRIMARY_ID, root / PRIMARY_DIR)
    if not is_portfolio_id(portfolio_id):
        raise ValueError(f"invalid portfolio id: {portfolio_id!r}")
    return PortfolioStore(portfolio_id, root / PORTFOLIOS_DIR / portfolio_id)


def store_for_row_id(data_root: Path | str, row_id: str) -> PortfolioStore | None:
    """Store for a ``/api/v1/portfolios`` row id (``autopilot`` or ``pf_<id>``); ``None`` for any other row."""
    if row_id == PRIMARY_ID:
        return portfolio_store(data_root)
    if row_id.startswith(VIRTUAL_PREFIX) and is_portfolio_id(row_id[len(VIRTUAL_PREFIX):]):
        return portfolio_store(data_root, row_id[len(VIRTUAL_PREFIX):])
    return None


def cohort_summary_path(data_root: Path | str, cohort: str = "forward_trial") -> Path:
    """Summary of a cohort of virtual portfolios, ``hl_portfolios/<cohort>.json`` (a file, never a portfolio dir)."""
    if not is_portfolio_id(cohort):
        raise ValueError(f"invalid cohort id: {cohort!r}")
    return Path(data_root) / PORTFOLIOS_DIR / f"{cohort}.json"


def virtual_portfolio_stores(data_root: Path | str) -> list[PortfolioStore]:
    """Every virtual portfolio that has a directory on disk, sorted by id."""
    base = Path(data_root) / PORTFOLIOS_DIR
    if not base.is_dir():
        return []
    return [portfolio_store(data_root, p.name) for p in sorted(base.iterdir()) if p.is_dir() and is_portfolio_id(p.name)]


__all__ = [
    "PORTFOLIOS_DIR",
    "PRIMARY_DIR",
    "PRIMARY_ID",
    "VIRTUAL_PREFIX",
    "PortfolioStore",
    "cohort_summary_path",
    "is_portfolio_id",
    "portfolio_store",
    "store_for_row_id",
    "virtual_portfolio_stores",
]
