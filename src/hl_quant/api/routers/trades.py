"""Trades journal and position/scanner history.

``/api/v1/trades/{trade_id}/timeline``, ``/positions/spread-history``, ``/scanner/pair-history``,
``/trades``.

Part of the ``create_app()`` split; see ``hl_quant.api.routers`` for the shared conventions.
"""

from __future__ import annotations

import re
from typing import Any

from fastapi import APIRouter, HTTPException, Query, Request, Response

from hl_quant.api.context import ApiContext
from hl_quant.api.fanout_limits import FailedPayloadCache, FanoutRateLimiter, hyperliquid_budget_error
from hl_quant.api.responses import prevalidated_json
from hl_quant.api.schemas import TradesResponse, TradeTimelineResponse
from hl_quant.common.hl_weight import weight_exceeded
from hl_quant.domain.strategy_registry import STRATEGY_REGISTRY


def register_trades_routes(router: APIRouter, ctx: ApiContext) -> None:
    """Register the ``trades`` routes on ``router`` (handlers moved verbatim from ``create_app``)."""
    api = ctx.api
    _cached_subroute = ctx.cached_subroute
    resolved_built_at = ctx.built_at
    resolved_data_root = ctx.data_root
    resolved_sha = ctx.build_sha
    # One history request reads up to four Hyperliquid series, so it spends the per-IP budget twice as fast.
    enforce_history_rate_limit = FanoutRateLimiter(cost=2).enforce
    failed_histories = FailedPayloadCache()

    @router.get("/api/v1/trades/{trade_id:path}/timeline", response_model=TradeTimelineResponse)
    def trade_timeline(trade_id: str, response: Response) -> dict[str, Any]:
        api._no_store(response)
        tid = str(trade_id or "").strip()
        if not tid or len(tid) > 200 or ".." in tid:
            raise HTTPException(status_code=400, detail="Invalid trade_id")
        payload = _cached_subroute(
            f"trade_timeline:{tid}",
            lambda: api.build_trade_timeline_payload(resolved_data_root, tid),
            cache_none=True,
        )
        if payload is None:
            raise HTTPException(status_code=404, detail=f"Trade timeline not found: {tid}")
        return payload

    _SPREAD_SYMBOL_RE = re.compile(r"^[A-Za-z0-9_:./ ()%+\-]{1,80}$")

    @router.get("/api/v1/positions/spread-history")
    def position_spread_history(
        request: Request, response: Response, strategy_id: str, symbol: str
    ) -> dict[str, Any]:
        api._no_store(response)
        sid = str(strategy_id or "").strip()
        sym = str(symbol or "").strip()
        if sid not in api._SPREAD_STRATEGY_FILES:
            raise HTTPException(status_code=404, detail="Unknown strategy_id")
        if not _SPREAD_SYMBOL_RE.match(sym) or ".." in sym:
            raise HTTPException(status_code=422, detail="Invalid symbol parameter")
        enforce_history_rate_limit(request)
        cache_key = ("position", sid, sym)
        try:
            payload = failed_histories.get(cache_key)
            if payload is None:
                payload = api.build_position_spread_payload(resolved_data_root, sid, sym)
                failed_histories.remember_if_failed(cache_key, payload)
        except Exception as exc:
            api.logger.warning("position_spread_history failed (%s): %s", sid, type(exc).__name__)
            raise HTTPException(status_code=502, detail="Spread history temporarily unavailable") from exc
        if payload is None:
            raise HTTPException(status_code=404, detail="Open position not found")
        return api._sanitize_json_inner(payload, expose_addr=False)

    _SCANNER_BASE_RE = re.compile(r"^[A-Za-z0-9_.\-]{1,32}$")
    _SCANNER_LEG_RE = re.compile(r"^[A-Za-z0-9_.\-]{1,16}:?[A-Za-z0-9_.\-]{1,32}$")

    @router.get("/api/v1/scanner/pair-history")
    def scanner_pair_history(
        request: Request,
        response: Response,
        kind: str,
        base: str,
        short: str | None = None,
        long: str | None = None,
        source: str | None = None,
    ) -> dict[str, Any]:
        api._no_store(response)
        k = str(kind or "").strip()
        b = str(base or "").strip()
        if k not in {"hip3", "spot_perp"}:
            raise HTTPException(status_code=422, detail="kind must be hip3 or spot_perp")
        if not _SCANNER_BASE_RE.match(b):
            raise HTTPException(status_code=422, detail="Invalid base parameter")
        legs = [str(x).strip() for x in (short, long) if x is not None]
        if len(legs) == 1 or any(not _SCANNER_LEG_RE.match(x) for x in legs):
            raise HTTPException(status_code=422, detail="short and long must be given together as builder:SYMBOL")
        src = str(source or "").strip() or None
        if src not in {None, "persistence", "live"}:
            raise HTTPException(status_code=422, detail="source must be persistence or live")
        enforce_history_rate_limit(request)
        cache_key = ("scanner", k, b, *legs, src)
        try:
            # Legs only select among pairs present in the scanner's own artifacts; they never reach the network
            # unless such a pair exists.
            payload = failed_histories.get(cache_key)
            if payload is None:
                payload = api.build_scanner_pair_payload(
                    resolved_data_root,
                    k,
                    b,
                    short=legs[0] if legs else None,
                    long=legs[1] if legs else None,
                    source=src,
                )
                failed_histories.remember_if_failed(cache_key, payload)
        except Exception as exc:
            api.logger.warning("scanner_pair_history failed (%s): %s", k, type(exc).__name__)
            raise HTTPException(status_code=502, detail="Scanner history temporarily unavailable") from exc
        if payload is None:
            raise HTTPException(status_code=404, detail="Scanner row not found")
        if weight_exceeded(payload.get("warnings")):
            raise hyperliquid_budget_error()
        return api._sanitize_json_inner(payload, expose_addr=False)

    @router.get("/api/v1/trades", response_model=TradesResponse)
    def trades_journal(
        response: Response,
        strategy: str | None = None,
        status: str = "closed",
        limit: int = Query(default=100, ge=1),
        window: str = "itd",
        epoch_id: str | None = None,
    ) -> Response:
        api._no_store(response)
        w_clean = api._validate_window(window, default="itd")
        e_clean = api._validate_epoch_id(epoch_id)
        e_key = api._resolve_epoch_cache_key(resolved_data_root, e_clean, build_sha=resolved_sha)
        norm_status = api._normalize_trades_status(status)
        s_arg, s_key = api._normalize_trades_strategy(strategy)
        if s_key == "__unknown__" and STRATEGY_REGISTRY.resolve(strategy) is None:
            raise HTTPException(status_code=404, detail="Unknown strategy")
        eff_limit = min(int(limit), 1000)
        key = f"trades:{s_key}:{norm_status}:{w_clean}:{e_key or ''}"
        payload = _cached_subroute(
            key,
            lambda: api.build_trades_payload(
                resolved_data_root,
                strategy=s_arg,
                status=norm_status,
                limit=1000,
                window=w_clean,
                build_sha=resolved_sha,
                built_at=resolved_built_at,
                epoch_id=e_key,
            ),
        )
        sliced_trades = list(payload.get("trades") or [])[:eff_limit]
        sliced_payload = {**payload, "trades": sliced_trades, "count": len(sliced_trades)}
        return prevalidated_json(sliced_payload, response)
