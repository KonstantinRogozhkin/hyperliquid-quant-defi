from __future__ import annotations

import math
import time
from typing import Mapping, Sequence

from hl_quant.alpha.carry.spot_perp.models import (
    PROXY_HEDGE_PAIRS,
    SPOT_TO_PERP_ALIASES,
    BorrowQuote,
    BorrowVerificationResult,
    SpotPerpPaperConfig,
)
from hl_quant.data.borrow_rates_public import BorrowGateDecision, BorrowReserveState, evaluate_borrow_gate


def _borrow_asset_aliases(asset: str) -> set[str]:
    """Return uppercase asset symbol plus 1:1 interchangeable HyperCore bridge equivalents.

    Cross-issuer proxy hedge pairs (``PROXY_HEDGE_PAIRS``, e.g. ``XAUT0 -> PAXG``, ``XMR2 -> XMR``)
    are explicitly excluded because borrowing the proxy perp underlying cannot deliver the distinct
    spot token required by a reverse spot-short leg.
    """
    key = str(asset or "").strip().upper()
    if not key:
        return set()
    aliases = {key}
    mapped = SPOT_TO_PERP_ALIASES.get(key)
    if mapped and (key, mapped.upper()) not in PROXY_HEDGE_PAIRS:
        aliases.add(mapped.upper())
    for spot_k, perp_v in SPOT_TO_PERP_ALIASES.items():
        spot_u = spot_k.upper()
        perp_u = perp_v.upper()
        if perp_u == key and (spot_u, perp_u) not in PROXY_HEDGE_PAIRS:
            aliases.add(spot_u)
    return aliases


def verify_live_borrow_availability(
    asset: str,
    *,
    required_notional_usd: float,
    borrow_quotes: Mapping[str, BorrowQuote | Sequence[BorrowQuote]] | Sequence[BorrowQuote] | None,
    max_quote_age_ms: int = 300_000,
    now_ms: int | None = None,
    max_utilization_pct: float = 95.0,
    max_borrow_apr_pct: float = 200.0,
) -> BorrowVerificationResult:
    """Verify fresh live spot-borrow availability and select the cheapest qualifying borrow APR.

    Strictly read-only. Checks quote freshness (``<= max_quote_age_ms``), venue borrowable flag,
    finite non-negative APR (``<= max_borrow_apr_pct``), utilization ceiling, and sufficient
    ``available_liquidity_usd >= required_notional_usd``.
    """
    asset_u = str(asset or "").strip().upper()
    if not math.isfinite(required_notional_usd) or required_notional_usd <= 0.0:
        return BorrowVerificationResult(
            asset=asset_u,
            verified=False,
            borrow_apr_pct=None,
            available_liquidity_usd=0.0,
            venue=None,
            quote_age_ms=None,
            reason="invalid_required_notional",
            selected_quote=None,
        )
    if not borrow_quotes or not asset_u:
        return BorrowVerificationResult(
            asset=asset_u,
            verified=False,
            borrow_apr_pct=None,
            available_liquidity_usd=0.0,
            venue=None,
            quote_age_ms=None,
            reason="no_borrow_quotes",
            selected_quote=None,
        )

    aliases = _borrow_asset_aliases(asset_u)
    exact_candidates: list[BorrowQuote] = []
    alias_candidates: list[BorrowQuote] = []

    def _collect(item: BorrowQuote, key_hint: str | None = None) -> None:
        q_asset = str(item.asset or key_hint or "").strip().upper()
        if q_asset == asset_u:
            exact_candidates.append(item)
        elif q_asset in aliases:
            alias_candidates.append(item)

    if isinstance(borrow_quotes, Mapping):
        for k, v in borrow_quotes.items():
            k_u = str(k or "").strip().upper()
            if isinstance(v, BorrowQuote):
                _collect(v, key_hint=k_u)
            elif isinstance(v, Sequence) and not isinstance(v, (str, bytes)):
                for sub in v:
                    if isinstance(sub, BorrowQuote):
                        _collect(sub, key_hint=k_u)
    else:
        for item in borrow_quotes:
            if isinstance(item, BorrowQuote):
                _collect(item)

    if not exact_candidates and not alias_candidates:
        return BorrowVerificationResult(
            asset=asset_u,
            verified=False,
            borrow_apr_pct=None,
            available_liquidity_usd=0.0,
            venue=None,
            quote_age_ms=None,
            reason="no_borrow_quotes",
            selected_quote=None,
        )

    ts_now = int(now_ms if now_ms is not None else time.time() * 1000)
    max_age = max(0, int(max_quote_age_ms))

    def _evaluate_pool(
        pool: Sequence[BorrowQuote],
    ) -> tuple[list[tuple[float, float, int, BorrowQuote]], set[str], float, int | None]:
        pool_qualifying: list[tuple[float, float, int, BorrowQuote]] = []
        pool_reasons: set[str] = set()
        pool_max_liq = 0.0
        pool_min_age: int | None = None

        for q in pool:
            obs_ms = int(q.observed_at_ms)
            age_ms = ts_now - obs_ms
            if obs_ms > 0 and age_ms >= 0:
                pool_min_age = age_ms if pool_min_age is None else min(pool_min_age, age_ms)
            if math.isfinite(q.available_liquidity_usd) and q.available_liquidity_usd > pool_max_liq:
                pool_max_liq = float(q.available_liquidity_usd)

            if not q.is_borrowable:
                pool_reasons.add("borrow_disabled")
                continue
            if not math.isfinite(q.borrow_apr_pct) or q.borrow_apr_pct < 0.0 or q.borrow_apr_pct > max_borrow_apr_pct:
                pool_reasons.add("invalid_borrow_rate")
                continue
            if obs_ms <= 0 or age_ms > max_age or age_ms < -60_000:
                pool_reasons.add("stale_borrow_quote")
                continue
            if q.utilization_pct is not None and (
                not math.isfinite(q.utilization_pct) or q.utilization_pct >= max_utilization_pct
            ):
                pool_reasons.add("borrow_utilization_too_high")
                continue
            if not math.isfinite(q.available_liquidity_usd) or q.available_liquidity_usd < required_notional_usd:
                pool_reasons.add("insufficient_borrow_liquidity")
                continue
            pool_qualifying.append((float(q.borrow_apr_pct), -float(q.available_liquidity_usd), max(0, age_ms), q))
        return pool_qualifying, pool_reasons, pool_max_liq, pool_min_age

    qualifying, failure_reasons, max_seen_liq, min_seen_age = (
        _evaluate_pool(exact_candidates) if exact_candidates else ([], set(), 0.0, None)
    )
    if not qualifying and alias_candidates:
        alias_qualifying, alias_reasons, alias_max_liq, alias_min_age = _evaluate_pool(alias_candidates)
        if alias_qualifying:
            qualifying = alias_qualifying
        else:
            failure_reasons.update(alias_reasons)
            max_seen_liq = max(max_seen_liq, alias_max_liq)
            if alias_min_age is not None:
                min_seen_age = alias_min_age if min_seen_age is None else min(min_seen_age, alias_min_age)

    if qualifying:
        qualifying.sort(key=lambda row: (row[0], row[1], row[2]))
        best_apr, _, best_age, best_q = qualifying[0]
        return BorrowVerificationResult(
            asset=asset_u,
            verified=True,
            borrow_apr_pct=round(best_apr, 4),
            available_liquidity_usd=round(float(best_q.available_liquidity_usd), 2),
            venue=str(best_q.venue),
            quote_age_ms=best_age,
            reason="ok",
            selected_quote=best_q,
        )

    reason_priority = (
        "insufficient_borrow_liquidity",
        "borrow_utilization_too_high",
        "stale_borrow_quote",
        "borrow_disabled",
        "invalid_borrow_rate",
        "no_borrow_quotes",
    )
    chosen_reason = next((r for r in reason_priority if r in failure_reasons), "no_borrow_quotes")
    return BorrowVerificationResult(
        asset=asset_u,
        verified=False,
        borrow_apr_pct=None,
        available_liquidity_usd=round(max_seen_liq, 2),
        venue=None,
        quote_age_ms=min_seen_age,
        reason=chosen_reason,
        selected_quote=None,
    )


def _evaluate_spot_perp_live_borrow(
    spot_token: str,
    base_symbol: str,
    *,
    is_proxy_hedge: bool,
    notional_usd: float,
    reserves: Mapping[str, BorrowReserveState] | None,
    cfg: SpotPerpPaperConfig,
    now_ms: int,
    fail_closed_override: bool | None = None,
) -> BorrowGateDecision:
    fail_closed = (
        bool(cfg.borrow_fail_closed_on_missing or cfg.require_verified_live_borrow)
        if fail_closed_override is None
        else bool(fail_closed_override)
    )
    max_age_s = max(1.0, float(cfg.max_borrow_quote_age_ms) / 1000.0)
    decision = evaluate_borrow_gate(
        spot_token,
        notional_usd,
        reserves,
        default_borrow_apr_pct=cfg.default_spot_borrow_apr_pct,
        max_utilization_pct=cfg.max_borrow_utilization_pct,
        min_available_usd=cfg.min_borrow_available_usd,
        max_age_s=max_age_s,
        now_ms=now_ms,
        fail_closed_on_missing=fail_closed,
    )
    if (
        decision.source in {"missing", "default_fallback"}
        and not is_proxy_hedge
        and str(spot_token).strip().upper() != str(base_symbol).strip().upper()
    ):
        alt = evaluate_borrow_gate(
            base_symbol,
            notional_usd,
            reserves,
            default_borrow_apr_pct=cfg.default_spot_borrow_apr_pct,
            max_utilization_pct=cfg.max_borrow_utilization_pct,
            min_available_usd=cfg.min_borrow_available_usd,
            max_age_s=max_age_s,
            now_ms=now_ms,
            fail_closed_on_missing=fail_closed,
        )
        if alt.source not in {"missing", "default_fallback"}:
            return alt
    return decision
