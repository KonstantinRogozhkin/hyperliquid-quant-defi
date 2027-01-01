"""Strategy detail, CSV export, updates feed and activity log.

``/api/v1/strategies/{strategy_id}`` (+ ``/export.csv``), ``/updates``, ``/activity``.

Part of the ``create_app()`` split; see ``hl_quant.api.routers`` for the shared conventions.
"""

from __future__ import annotations

from collections import Counter
import re
from typing import Any

from fastapi import APIRouter, HTTPException, Query, Response

from hl_quant.common.env import expose_account_address
from hl_quant.api.context import ApiContext
from hl_quant.api.execution_dry_run import read_execution_dry_run
from hl_quant.portfolio.nmr_hedge_desk import NMR_HEDGE_BOOKS


def register_strategies_routes(router: APIRouter, ctx: ApiContext) -> None:
    """Register the ``strategies`` routes on ``router`` (handlers moved verbatim from ``create_app``)."""
    api = ctx.api
    _cached_subroute = ctx.cached_subroute
    build_payload = ctx.build_payload
    resolved_data_root = ctx.data_root
    should_warmup = ctx.should_warmup

    @router.get("/api/v1/nmr-hedge")
    def nmr_hedge_status(
        response: Response,
        max_history: int = Query(default=180, ge=1),
        strategy: str = Query(default="nmr_hedge_paper", json_schema_extra={"enum": [*NMR_HEDGE_BOOKS]}),
    ) -> dict[str, Any]:
        """Read-only Counter-NMR forward-paper hedge state and ledger history."""
        from hl_quant.api.nmr_hedge import build_nmr_hedge_payload

        api._no_store(response)
        if strategy not in NMR_HEDGE_BOOKS:
            raise HTTPException(status_code=422, detail="Unknown Counter-NMR book")
        eff_max = min(int(max_history), 500)
        return _cached_subroute(
            f"{strategy}:{eff_max}",
            lambda: build_nmr_hedge_payload(
                resolved_data_root,
                tail_fn=lambda path, n: api._tail_jsonl_lines(path, max_lines=n),
                sanitize_fn=api.sanitize_json,
                max_history=eff_max,
                artifact_dir=NMR_HEDGE_BOOKS[strategy],
            ),
            include_worker_status=False,
        )

    @router.get("/api/v1/strategies/{strategy_id}")
    def strategy_detail(strategy_id: str, response: Response) -> dict[str, Any]:
        from hl_quant.hl_strategy_updates import (
            STRATEGY_ID_ALIASES,
            STRATEGY_MANDATES,
            build_strategy_detail_payload,
        )

        api._no_store(response)
        if len(strategy_id) > 64:
            raise HTTPException(status_code=404, detail=f"Unknown strategy: {strategy_id}")
        resolved_id = api._resolve_strategy_route_id(strategy_id, STRATEGY_ID_ALIASES)
        if resolved_id not in api.STRATEGY_NAMES and resolved_id not in STRATEGY_MANDATES:
            raise HTTPException(status_code=404, detail=f"Unknown strategy: {strategy_id}")
        snapshot = ctx.analytics_cache.get(allow_stale=should_warmup)
        payload = _cached_subroute(
            f"strategy_detail:{resolved_id}",
            lambda: build_strategy_detail_payload(resolved_data_root, resolved_id, analytics=snapshot.raw),
            source_version=snapshot.version,
        )
        if payload is None:
            raise HTTPException(status_code=404, detail=f"Unknown strategy: {strategy_id}")
        dry_run = read_execution_dry_run(resolved_data_root, resolved_id)
        return payload if dry_run is None else {**payload, "execution_dry_run": dry_run}

    @router.get("/api/v1/strategies/{strategy_id}/export.csv")
    def strategy_export_csv(strategy_id: str) -> Response:
        from hl_quant.hl_strategy_updates import (
            STRATEGY_ID_ALIASES,
            STRATEGY_MANDATES,
            render_strategy_csv,
        )

        if len(strategy_id) > 64:
            raise HTTPException(status_code=404, detail=f"Unknown strategy: {strategy_id}")
        resolved_id = api._resolve_strategy_route_id(strategy_id, STRATEGY_ID_ALIASES)
        if resolved_id not in api.STRATEGY_NAMES and resolved_id not in STRATEGY_MANDATES:
            raise HTTPException(status_code=404, detail=f"Unknown strategy: {strategy_id}")
        snapshot = ctx.analytics_cache.get(allow_stale=should_warmup)
        csv_res = _cached_subroute(
            f"strategy_csv:{resolved_id}",
            lambda: render_strategy_csv(resolved_data_root, resolved_id, analytics=snapshot.sanitized),
            source_version=snapshot.version,
        )
        if csv_res is None:
            raise HTTPException(status_code=404, detail=f"Unknown strategy: {strategy_id}")
        safe_fname = re.sub(r"[^A-Za-z0-9_.-]", "_", resolved_id)
        return Response(
            content=str(csv_res),
            media_type="text/csv; charset=utf-8",
            headers={
                "Content-Disposition": f'attachment; filename="{safe_fname}.csv"',
                "Cache-Control": "no-store",
            },
        )

    @router.get("/api/v1/updates")
    def strategy_updates(
        response: Response,
        strategy_id: str | None = None,
        limit: int = Query(default=50, ge=1),
    ) -> dict[str, Any]:
        from hl_quant.hl_strategy_updates import (
            STRATEGY_ID_ALIASES,
            STRATEGY_MANDATES,
            build_strategy_updates_feed,
        )

        api._no_store(response)
        eff_lim = min(int(limit), 200)
        raw_sid = (strategy_id or "").strip()[:64] or None
        eff_sid = None if raw_sid is None else api._resolve_strategy_route_id(raw_sid, STRATEGY_ID_ALIASES)
        if eff_sid is not None and eff_sid not in api.STRATEGY_NAMES and eff_sid not in STRATEGY_MANDATES:
            raise HTTPException(status_code=404, detail="Unknown strategy")
        # One cache entry for every ``limit``, one row longer than the largest: that row says there is more.
        feed = _cached_subroute(
            f"updates:{eff_sid or 'all'}",
            lambda: build_strategy_updates_feed(resolved_data_root, strategy_id=eff_sid, limit=201),
            include_worker_status=False,
        )
        return {"updates": feed[:eff_lim], "limit": eff_lim, "truncated": len(feed) > eff_lim}

    @router.get("/api/v1/activity")
    def activity_log(response: Response, limit: int = Query(default=500, ge=1)) -> dict[str, Any]:
        """Unified chronological feed of every recorded system action (Live Desk "Activity Log")."""
        from hl_quant.hl_activity_log import MAX_LIMIT, build_activity_log_payload

        api._no_store(response)
        eff_lim = min(int(limit), MAX_LIMIT)
        expose_addr = expose_account_address()

        def _build_activity() -> dict[str, Any]:
            payload = build_activity_log_payload(
                resolved_data_root,
                tail_fn=lambda path, n: api._tail_jsonl_lines(path, max_lines=n),
                limit=MAX_LIMIT,
                build_info=dict(build_payload),
            )
            # Titles/details may quote raw exchange or job errors: apply the same error-text redaction
            # (bot tokens, 64-hex keys, EVM addresses) that ``sanitize_json`` applies to error keys.
            for ev in payload["events"]:
                for key in ("title_en", "title_ru", "detail_en", "detail_ru"):
                    if isinstance(ev.get(key), str):
                        ev[key] = api._redact_error_text(ev[key], expose_addr=expose_addr)
            return payload

        base_payload = _cached_subroute("activity", _build_activity)
        events = list(base_payload.get("events") or [])[:eff_lim]
        total = int(base_payload.get("total_available") or len(events))
        return {
            **base_payload,
            "limit": eff_lim,
            "truncated": total > eff_lim,
            "events": events,
            "counts": {
                "level": dict(Counter(e["level"] for e in events)),
                "category": dict(Counter(e["category"] for e in events)),
                "mode": dict(Counter(e["mode"] for e in events)),
            },
        }
