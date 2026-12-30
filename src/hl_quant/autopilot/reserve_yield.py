"""The live Tier-0 / HLP reserve rate of the paper books, read from the desk's snapshots under ``data_root``.

The books, their CLIs and the payback report take the benchmark from here, and the fund reads its Tier-0 rate with the
same function (``sleeve_metrics``), so all of them price idle cash alike; the fund's own reserve guard
(``reserve_guard``) stops the books' yield too. Accrual math is in
``hl_quant.portfolio.reserve_sweep``. Keep module-level imports light: every paper book's job loads this module.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from hl_quant.common.io import dict_or_empty, read_json_safe
from hl_quant.common.num import lenient_float as _sf
from hl_quant.portfolio.reserve_sweep import idle_cash_reserve_accrual

_HYPEREVM_TIER0_POOL_KEYS: tuple[tuple[str, str], ...] = (
    ("morpho_feusd_apy_pct", "morpho_feusd_tvl_usd"),
    ("hyperlend_usdc_apy_pct", "hyperlend_usdc_tvl_usd"),
    ("felix_usdc_apy_pct", "felix_usdc_tvl_usd"),
    ("morpho_feusdt0_apy_pct", "morpho_feusdt0_tvl_usd"),
    ("hyperbeat_usdc_apy_pct", "hyperbeat_usdc_tvl_usd"),
    ("felix_feusd_stability_apy_pct", "felix_feusd_stability_tvl_usd"),
    ("hyperliquid_earn_usdc_apy_pct", "hyperliquid_earn_usdc_tvl_usd"),
)

_CROSS_CHAIN_TIER0_POOL_KEYS: tuple[tuple[str, str], ...] = (
    ("arb_morpho_gtusdgp_apy_pct", "arb_morpho_gtusdgp_tvl_usd"),
)


def compute_tier0_lending_apr_from_snapshots(
    ys_doc: dict[str, Any] | None,
    evm_doc: dict[str, Any] | None = None,
    *,
    default_tier0_apr_pct: float = 10.42,
    min_tvl_usd: float = 1_000_000.0,
) -> float | None:
    """Resolve live Tier-0 lending APR across all 7 HyperEVM pools + cross-chain Tier-0 top-3 average."""
    from hl_quant.hl_hyperevm_yield_stack import is_tier0_lending_pool_eligible

    tier0_candidates: list[float] = []
    cross_chain_tier0: list[float] = []
    if isinstance(ys_doc, dict):
        ys_in = ys_doc["inputs"] if isinstance(ys_doc.get("inputs"), dict) else ys_doc
        for apy_key, tvl_key in _HYPEREVM_TIER0_POOL_KEYS:
            if not is_tier0_lending_pool_eligible(ys_in, apy_key):
                continue
            apy_v = _sf(ys_in.get(apy_key), 0.0)
            tvl_v = ys_in.get(tvl_key)
            if apy_v > 0.0 and (tvl_v is None or _sf(tvl_v, 0.0) >= min_tvl_usd):
                tier0_candidates.append(min(25.0, apy_v))
        for apy_key, tvl_key in _CROSS_CHAIN_TIER0_POOL_KEYS:
            apy_v = _sf(ys_in.get(apy_key), 0.0)
            tvl_v = ys_in.get(tvl_key)
            if apy_v > 0.0 and (tvl_v is None or _sf(tvl_v, 0.0) >= max(min_tvl_usd, 5_000_000.0)):
                cross_chain_tier0.append(min(25.0, apy_v))

    if not tier0_candidates and isinstance(evm_doc, dict):
        for key in ("tier0_lending_apr_pct", "tier0_apr_pct", "best_stable_lending_apr_pct", "stable_lending_apr_pct"):
            val = _sf(evm_doc.get(key), 0.0)
            if val > 0.0:
                tier0_candidates.append(min(25.0, val))
        evm_in = evm_doc["inputs"] if isinstance(evm_doc.get("inputs"), dict) else evm_doc
        for apy_key, tvl_key in _HYPEREVM_TIER0_POOL_KEYS:
            if not is_tier0_lending_pool_eligible(evm_in, apy_key):
                continue
            apy_v = _sf(evm_in.get(apy_key), 0.0)
            tvl_v = evm_in.get(tvl_key)
            if apy_v > 0.0 and (tvl_v is None or _sf(tvl_v, 0.0) >= min_tvl_usd):
                tier0_candidates.append(min(25.0, apy_v))

    if cross_chain_tier0:
        hevm_best = max(tier0_candidates) if tier0_candidates else float(default_tier0_apr_pct)
        top_pools = sorted([hevm_best, *cross_chain_tier0], reverse=True)[:3]
        return sum(top_pools) / len(top_pools)
    if tier0_candidates:
        return max(tier0_candidates)
    return None


def resolve_live_reserve_benchmark_apr(
    data_root: Path | None,
    *,
    default_tier0_apr_pct: float = 10.42,
    default_hlp_apr_pct: float = 11.0,
) -> tuple[float, float, float]:
    """Resolve live Tier-0 stable lending APR, HLP APR, and ``max(tier0_apr, hlp_apr)``."""
    tier0_apr = float(default_tier0_apr_pct)
    hlp_apr = float(default_hlp_apr_pct)
    if data_root is None:
        return tier0_apr, hlp_apr, max(tier0_apr, hlp_apr)

    roots = [data_root]
    paper_sub = data_root / "paper"
    if paper_sub != data_root:
        roots.append(paper_sub)

    for root in roots:
        ys_doc = read_json_safe(root / "hl_hyperevm_yield_stack" / "snapshot.json")
        evm_doc = read_json_safe(root / "hl_hyperevm_defi" / "snapshot.json")
        resolved_t0 = compute_tier0_lending_apr_from_snapshots(
            ys_doc,
            evm_doc,
            default_tier0_apr_pct=float(default_tier0_apr_pct),
        )
        if resolved_t0 is not None:
            tier0_apr = resolved_t0
            break

    for root in roots:
        oc_doc = read_json_safe(root / "hl_onchain_events" / "latest_snapshot.json")
        if oc_doc:
            mm_pnl = dict_or_empty(oc_doc.get("hlp_mm_pnl"))
            for cand in (oc_doc.get("hlp_apr_pct"), oc_doc.get("hlp_apr"), mm_pnl.get("hlp_apr_pct")):
                val = _sf(cand, 0.0)
                if val > 0.0:
                    hlp_apr = val
                    return tier0_apr, hlp_apr, max(tier0_apr, hlp_apr)
        evm_doc = read_json_safe(root / "hl_hyperevm_defi" / "snapshot.json")
        if evm_doc:
            val = _sf(evm_doc.get("hlp_apr_pct"), 0.0)
            if val > 0.0:
                hlp_apr = val
                return tier0_apr, hlp_apr, max(tier0_apr, hlp_apr)
            for vault in (evm_doc.get("vaults") or []):
                if isinstance(vault, dict) and "hlp" in str(vault.get("name") or "").lower():
                    v_apr = _sf(vault.get("apr_pct"), 0.0)
                    if v_apr > 0.0:
                        hlp_apr = v_apr
                        return tier0_apr, hlp_apr, max(tier0_apr, hlp_apr)
        ys_doc = read_json_safe(root / "hl_hyperevm_yield_stack" / "snapshot.json")
        if ys_doc:
            ys_in = ys_doc["inputs"] if isinstance(ys_doc.get("inputs"), dict) else ys_doc
            val = _sf(ys_in.get("hlp_apr_pct"), 0.0)
            if val > 0.0:
                hlp_apr = val
                return tier0_apr, hlp_apr, max(tier0_apr, hlp_apr)

    return tier0_apr, hlp_apr, max(tier0_apr, hlp_apr)


def reserve_yield_blocked(data_root: Path | None, now_ms: int) -> bool:
    """True while the fund's reserve guard refuses Tier-0 yield (USDT0 off peg, stale quote or protocol data).

    The fund books 0 on its own reserve then, and it also takes the books' return, so their idle cash must
    not keep earning a rate nobody observed. A data root without the worker's peg quote has no guard.
    """
    from hl_quant.autopilot.reserve_guard import QUOTE_FILE, reserve_guard

    if data_root is None or not (data_root / QUOTE_FILE).is_file():
        return False
    return reserve_guard(data_root, now_ms).blocked


def accrue_idle_cash_reserve_yield(
    state: dict[str, Any],
    *,
    now_ms: int,
    locked_capital_usd: float,
    equity_usd: float,
    reserve_apr_pct: float | None = None,
    data_root: Path | None = None,
    has_open_positions: bool = False,
    margin_buffer_share: float = 0.05,
    dt_cap_hours: float = 24.0,
    prev_tick_ms: int | None = None,
    enabled: bool = True,
) -> dict[str, Any]:
    """Compute idempotent Tier-0 reserve yield accrual on unallocated sleeve cash.

    Resolves live Tier-0 stablecoin lending APR via ``resolve_live_reserve_benchmark_apr`` when
    ``reserve_apr_pct`` is ``None``. A blocked reserve guard makes any rate 0, as in the fund: the CLIs pass a number.
    Never double-accrues when ``now_ms <= last_idle_accrual_ms``.
    """
    if not enabled:
        eff_apr = 0.0
    elif reserve_yield_blocked(data_root, now_ms):
        eff_apr = 0.0
    elif reserve_apr_pct is not None:
        eff_apr = max(0.0, _sf(reserve_apr_pct, 0.0))
    else:
        eff_apr = max(0.0, resolve_live_reserve_benchmark_apr(data_root)[0])

    return idle_cash_reserve_accrual(
        state,
        now_ms=now_ms,
        locked_capital_usd=locked_capital_usd,
        equity_usd=equity_usd,
        reserve_apr_pct=eff_apr,
        has_open_positions=has_open_positions,
        margin_buffer_share=margin_buffer_share,
        dt_cap_hours=dt_cap_hours,
        prev_tick_ms=prev_tick_ms,
        enabled=enabled,
    )
