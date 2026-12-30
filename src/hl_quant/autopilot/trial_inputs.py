"""Freeze the inputs of the virtual portfolios' ticks and name the economic revision of the code.

``freeze_inputs`` copies the child books, benchmarks, circuit breaker, reserve quotes and the Cboe SKEW close every
tick reads, and fails if a writer touched them meanwhile. ``economic_revision`` hashes the code that moves P&L (frontend
releases and docs do not count); the forward-trial summary logs each change of it.
"""

from __future__ import annotations

import hashlib
import json
from functools import lru_cache
from pathlib import Path
from typing import Any

from hl_quant.portfolio.cboe_skew_filter import CBOE_SKEW_FILES
from hl_quant.portfolio.issuer_peg import ISSUER_PRICE_FILE
from hl_quant.portfolio.pt_series import PT_SERIES_FILE
from hl_quant.portfolio.shadow_sleeve_exposures import SHADOW_ORTHOGONAL_SLEEVE_FOLDERS
from hl_quant.domain.strategy_registry import telemetry_sleeve_folders

_FOLDERS = {
    "hl_metamodel",
    "hl_mm_paper_queue",
    "hl_mm_testnet",
    "hl_hlp_hedge",
    "hl_hip3",
    "hl_hip3_arb",
    "hl_spot_perp_paper",
    "hl_onchain_events",
    "hl_benchmarks",
    "hl_hyperevm_yield_stack",
    "hl_hyperevm_defi",
    "hl_frontier_history",
    "hl_xs_session_vol_paper",
    "hl_promoted_alpha_pool_paper",
}
_FILES = {
    "state.json",
    "ticks.parquet",
    "trades.parquet",
    "summary.json",
    "snapshot.json",
    "latest_summary.json",
    "latest_snapshot.json",
    "daily_closes.json",
    "coin_closes.json",
    "pool_summary.json",
}


def digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), default=str).encode()).hexdigest()


@lru_cache(maxsize=1)
def economic_revision() -> str:
    """Do not restart an experiment for frontend releases or daily changes in market rates."""
    source = Path(__file__).resolve().parents[1]
    files = {
        p
        for sub in ("autopilot", "alpha", "analytics", "apps", "portfolio", "domain", "execution", "risk")
        for p in (source / sub).rglob("*.py")
    }
    for pattern in (
        "hl_*paper*.py",
        "common/num.py",  # parses every rate and weight, e.g. ``lenient_float`` of the reserve yield
        "hl_payback.py",
        "hl_promoted_alpha_pool.py",
        "hl_testnet_executor.py",
        "hl_gate_counterfactual.py",
        "persistence_clock.py",
        "hl_circuit_breaker.py",
        "hl_analytics_risk.py",
        "hl_portfolio_netting.py",
        "hl_boros_fixed_funding.py",
        "strategy_sandbox.py",
        "hl_funding_survival.py",
    ):
        files.update(source.glob(pattern))
    return digest({str(p.relative_to(source)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files})


def _inventory(root: Path) -> dict[Path, tuple[int, int, int]]:
    paths = {
        Path("circuit_breaker.json"),
        Path("hl_autopilot/reserve_peg.json"),
        Path("hl_autopilot/ticks.parquet"),  # the fund's ticks carry the Tier-0 rate of every past day
        Path(ISSUER_PRICE_FILE),
        Path(PT_SERIES_FILE),
        *(Path(name) for name in CBOE_SKEW_FILES),
    }
    paths.update(
        Path(folder) / name
        for folder in _FOLDERS | set(telemetry_sleeve_folders().values()) | set(SHADOW_ORTHOGONAL_SLEEVE_FOLDERS.values())
        for name in _FILES
    )
    stamps = {}
    for rel in sorted(paths):
        path = root / rel
        if path.is_file():
            st = path.stat()
            stamps[rel] = (st.st_ino, st.st_mtime_ns, st.st_size)
    decisions_dir = root / "hl_ai_council" / "decisions"
    if decisions_dir.is_dir():
        for path in sorted(decisions_dir.glob("*/latest.json")):
            if path.is_file():
                rel = path.relative_to(root)
                st = path.stat()
                stamps[rel] = (st.st_ino, st.st_mtime_ns, st.st_size)
    return stamps


def freeze_inputs(root: Path, frozen: Path, market: dict[str, Any]) -> str:
    """Detect concurrent updates, including replacements, before any profile is run."""
    before = _inventory(root)
    receipts = {"market": digest(market)}
    for rel in before:
        dest = frozen / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        sha = hashlib.sha256()
        with (root / rel).open("rb") as src, dest.open("wb") as dst:
            while block := src.read(1024 * 1024):
                sha.update(block)
                dst.write(block)
        receipts[str(rel)] = sha.hexdigest()
    if before != _inventory(root):
        raise RuntimeError("Trial inputs changed while taking snapshot")
    return digest(receipts)
