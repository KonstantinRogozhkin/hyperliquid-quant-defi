"""Read-only portfolio snapshots.

``/api/v1/v2/architecture``, ``/metamodel/positions``, ``/hip3/persistence``, ``/spot-perp``,
``/portfolios``, ``/autopilot``.

Part of the ``create_app()`` split; see ``hl_quant.api.routers`` for the shared conventions.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from fastapi import APIRouter, HTTPException, Response

from hl_quant.api.analytics_cache import AnalyticsSnapshot
from hl_quant.api.context import ApiContext
from hl_quant.api.responses import prevalidated_json
from hl_quant.api.schemas import PortfolioCompareResponse, PortfolioDetailResponse, V2ArchitectureResponse
from hl_quant.common.portfolio_store import cohort_summary_path, portfolio_store


def register_portfolio_routes(router: APIRouter, ctx: ApiContext) -> None:
    """Register the ``portfolio`` routes on ``router`` (handlers moved verbatim from ``create_app``)."""
    api = ctx.api
    _cached_subroute = ctx.cached_subroute
    resolved_data_root = ctx.data_root
    should_warmup = ctx.should_warmup

    @router.get("/api/v1/v2/architecture", response_model=V2ArchitectureResponse)
    def v2_architecture(response: Response) -> Response:
        api._no_store(response)
        payload = _cached_subroute(
            "v2_architecture",
            lambda: api.build_v2_architecture_payload(resolved_data_root),
            include_realtime_v2=True,
        )
        return prevalidated_json(payload, response)

    @router.get("/api/v1/metamodel/positions")
    def metamodel_positions(response: Response) -> dict[str, Any]:
        api._no_store(response)

        def _build() -> dict[str, Any]:
            positions = api._read_metamodel_positions(resolved_data_root)
            state = api._read_json(resolved_data_root / "hl_metamodel" / "state.json") or {}
            worker = api._read_json(resolved_data_root / api.ARTIFACT_FILES["worker_status"])
            job = next((j for j in api._worker_job_states_signature(worker) if j[0] == "metamodel_paper"), None)
            tick_ms = api._opt_float(state.get("last_tick_hour_ms"))
            return {
                "count": len(positions),
                "positions": positions,
                # The book of a job that is off keeps its last positions: say how old they are.
                "disabled": job is not None and (job[1] == "disabled" or not job[2]),
                "observed_at_utc": (
                    datetime.fromtimestamp(tick_ms / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
                    if tick_ms
                    else None
                ),
            }

        return _cached_subroute("metamodel_positions", _build)

    @router.get("/api/v1/hip3/persistence")
    def hip3_persistence(response: Response) -> dict[str, Any]:
        api._no_store(response)
        return _cached_subroute(
            "hip3_persistence",
            lambda: {
                "frontier_history": api._read_json(resolved_data_root / "hl_frontier_history" / "latest_summary.json"),
                "hip3": api._read_json(resolved_data_root / "hl_hip3_arb" / "snapshot.json"),
                "hip3_paper": api._read_json(resolved_data_root / "hl_hip3_paper" / "state.json"),
                "hip3_paper_ticks": api._read_parquet_tail(
                    resolved_data_root / "hl_hip3_paper" / "ticks.parquet", limit=100
                ),
                "boros": api._read_json(resolved_data_root / "hl_boros" / "snapshot.json"),
                "yield_stack": api._read_json(resolved_data_root / "hl_hyperevm_yield_stack" / "snapshot.json"),
                "history_tail": api._read_parquet_tail(
                    resolved_data_root / "hl_frontier_history" / "hip3_history.parquet", limit=100
                ),
            },
        )

    @router.get("/api/v1/spot-perp")
    def spot_perp(response: Response) -> dict[str, Any]:
        api._no_store(response)

        def _build() -> dict[str, Any]:
            scan = api._read_json(resolved_data_root / "hl_spot_perp_paper" / "snapshot.json") or api._read_json(
                resolved_data_root / "hl_spot_perp_arb" / "snapshot.json"
            )
            return {
                "state": api._read_json(resolved_data_root / "hl_spot_perp_paper" / "state.json"),
                "scan": scan,
                "ticks": api._read_parquet_tail(resolved_data_root / "hl_spot_perp_paper" / "ticks.parquet", limit=200),
                "trades": api._read_parquet_tail(resolved_data_root / "hl_spot_perp_paper" / "trades.parquet", limit=100),
            }

        return _cached_subroute("spot_perp", _build)

    def _compare_payload(snapshot: AnalyticsSnapshot, *, stale_for: Response | None = None) -> Any:
        from hl_quant.hl_portfolio_compare import build_portfolio_compare_payload

        return _cached_subroute(
            "portfolios",
            lambda: build_portfolio_compare_payload(resolved_data_root, analytics=snapshot.raw),
            source_version=snapshot.version,
            stale_for=stale_for,
        )

    # The site often stands idle longer than a copy may be served, and the home page opens with this payload.
    ctx.warmers.append(lambda: _compare_payload(ctx.analytics_cache.get()))

    @router.get("/api/v1/portfolios", response_model=PortfolioCompareResponse)
    def portfolios(response: Response) -> Response:
        """Every running portfolio side by side: results, daily equity curve, open positions."""
        api._no_store(response)
        snapshot = ctx.analytics_cache.get(allow_stale=should_warmup)
        return prevalidated_json(_compare_payload(snapshot, stale_for=response), response)

    @router.get("/api/v1/portfolios/live")
    def portfolios_live(response: Response) -> dict[str, Any]:
        """Open P&L and equity at live prices between ticks, keyed by portfolio id.

        Reads the public market-data daemon snapshot; when it is missing or stale every portfolio keeps
        its tick values and ``marks.live`` is false. Recomputed at most every 2 seconds.
        """
        from hl_quant.hl_live_marks import build_live_overlay

        api._no_store(response)
        snapshot = ctx.analytics_cache.get(allow_stale=should_warmup)
        base = _compare_payload(snapshot, stale_for=response)

        def _build() -> dict[str, Any]:
            return build_live_overlay(resolved_data_root, base if isinstance(base, dict) else {})

        return _cached_subroute("portfolios_live", _build, source_version=snapshot.version, ttl_seconds=2)

    @router.get("/api/v1/portfolios/{portfolio_id}", response_model=PortfolioDetailResponse)
    def portfolio_detail(portfolio_id: str, response: Response) -> Response:
        """One fund portfolio in full: ``autopilot`` or a virtual ``pf_<id>`` from ``/api/v1/portfolios``.

        Results, curve and open positions as on the compare page, plus its state, limits, minute risk
        watch and the tail of its tick and rebalance ledgers.
        """
        from hl_quant.common.portfolio_store import store_for_row_id
        from hl_quant.hl_portfolio_compare import build_portfolio_detail_payload

        api._no_store(response)
        if store_for_row_id(resolved_data_root, portfolio_id) is None:
            raise HTTPException(status_code=404, detail="not a fund portfolio")
        snapshot = ctx.analytics_cache.get(allow_stale=should_warmup)
        base = _compare_payload(snapshot, stale_for=response)
        listed = {p.get("id") for p in (base or {}).get("portfolios") or [] if isinstance(p, dict)}
        if portfolio_id not in listed:
            # Checked before caching: an unknown id never gets a cache entry of its own.
            raise HTTPException(status_code=404, detail="portfolio not found")
        out = _cached_subroute(
            f"portfolio_detail:{portfolio_id}",
            lambda: build_portfolio_detail_payload(resolved_data_root, portfolio_id, _compare_payload(snapshot)),
            source_version=snapshot.version,
            stale_for=response,
        )
        if out is None:
            raise HTTPException(status_code=404, detail="portfolio not found")
        return prevalidated_json(out, response)

    @router.get("/api/v1/autopilot")
    def autopilot(response: Response) -> dict[str, Any]:
        api._no_store(response)
        return _cached_subroute(
            "autopilot",
            lambda: {
                "state": api.normalize_autopilot_state(
                    api._read_json(portfolio_store(resolved_data_root).state),
                    ticks_path=portfolio_store(resolved_data_root).ticks,
                ),
                "risk_watch": api._public_risk_watch(resolved_data_root),
                "forward_trial": api._read_json(cohort_summary_path(resolved_data_root)),
                "ticks": api._read_parquet_tail(portfolio_store(resolved_data_root).ticks, limit=200),
                "rebalances": api._read_parquet_tail(portfolio_store(resolved_data_root).rebalances, limit=100),
            },
            include_risk_watch=True,
        )
