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
from hl_quant.portfolio.finzdata_macro_filter import FINZDATA_MACRO_FILES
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


# Code that decides a weight, a fill, a price, a rate or a cost of the fund and of the books it holds: whole packages,
# then single files outside them. ``test_economic_revision`` fails when one of these files starts to import a module
# that is neither here nor on its list of modules that move no money.
_ECONOMIC_PACKAGES = ("alpha", "analytics", "apps", "autopilot", "data", "domain", "execution", "portfolio", "risk")
_ECONOMIC_FILES = (
    "hl_*paper*.py",
    "alpha_families.py",  # the market panel the promoted models read
    "cex_perp_public.py",  # quotes and funding of the CEX legs
    "common/config_loader.py",  # how the YAML parameters of the books are merged
    "common/deadband.py",
    "common/num.py",  # parses every rate and weight, e.g. ``lenient_float`` of the reserve yield
    "common/v6_books.py",  # which private book fills a V6 slot
    "cross_dex_scanner.py",  # quotes, book VWAP and entry basis of the carry books
    "execution_stress.py",  # child slices, depth and the settlement overlay of the carry books
    "funding_arb.py",
    "hl_analytics_risk.py",
    "hl_boros_fixed_funding.py",
    "hl_capital_efficiency.py",  # yield on locked margin, stressed margin of the overlay
    "hl_circuit_breaker.py",
    "hl_funding_survival.py",
    "hl_gate_counterfactual.py",
    "hl_hip3_builder_arb.py",
    "hl_hyperevm_defi.py",  # the peg behind the reserve guard
    "hl_hyperevm_yield_stack.py",  # Tier-0 pools and the rates of the Yield Stack
    "hl_liquidation_and_funding_alpha.py",
    "hl_lob_tkan.py",
    "hl_mm_avellaneda_stoikov.py",
    "hl_mm_ev_model.py",
    "hl_onchain_event_alpha.py",
    "hl_payback.py",
    "hl_portfolio_netting.py",
    "hl_promoted_alpha_pool.py",
    "hl_rl_alpha_ensemble.py",
    "hl_spot_perp_arb.py",
    "hl_testnet_executor.py",
    "hl_xs_meta_combiner.py",
    "mm_paper_corrections.py",
    "paper_tracker.py",
    "persistence_clock.py",
    "promoted_evaluation.py",
    "promoted_pool_policy.py",  # the pool's cap at each stage
    "scheduling/jobs/*.py",  # the books' parameters that stay in code: clips, margin buffers, blackouts
    "strategy_sandbox.py",
)


def economic_files() -> dict[str, Path]:
    """Every file ``economic_revision`` hashes, by its path inside the package."""
    source = Path(__file__).resolve().parents[1]
    files = {p for package in _ECONOMIC_PACKAGES for p in (source / package).rglob("*.py")}
    for pattern in _ECONOMIC_FILES:
        files.update(source.glob(pattern))
    return {str(p.relative_to(source)): p for p in files}


@lru_cache(maxsize=1)
def economic_revision() -> str:
    """Do not restart an experiment for frontend releases or daily changes in market rates."""
    return digest({name: hashlib.sha256(p.read_bytes()).hexdigest() for name, p in economic_files().items()})


def _inventory(root: Path) -> dict[Path, tuple[int, int, int]]:
    paths = {
        Path("circuit_breaker.json"),
        Path("hl_autopilot/reserve_peg.json"),
        Path("hl_autopilot/ticks.parquet"),  # the fund's ticks carry the Tier-0 rate of every past day
        Path(ISSUER_PRICE_FILE),
        Path(PT_SERIES_FILE),
        *(Path(name) for name in CBOE_SKEW_FILES),
        *(Path(name) for name in FINZDATA_MACRO_FILES),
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
