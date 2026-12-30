"""Payback, events, testnet attribution and scheduler status.

``/api/v1/payback``, ``/events/latest``, ``/attribution``, ``/scheduler/status``.

Part of the ``create_app()`` split; see ``hl_quant.api.routers`` for the shared conventions.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from fastapi import APIRouter, Query, Request, Response

from hl_quant.api.allora import build_allora_status_payload
from hl_quant.api.context import ApiContext
from hl_quant.api.fanout_limits import FanoutRateLimiter
from hl_quant.api.responses import prevalidated_json
from hl_quant.api.schemas import AlloraStatusResponse, PaybackResponse


def register_telemetry_routes(router: APIRouter, ctx: ApiContext) -> None:
    """Register the ``telemetry`` routes on ``router`` (handlers moved verbatim from ``create_app``)."""
    api = ctx.api
    _build_overview_payload = ctx.build_overview_payload
    _cached_subroute = ctx.cached_subroute
    build_payload = ctx.build_payload
    resolved_data_root = ctx.data_root
    allora_rate_limiter = FanoutRateLimiter()

    @router.get("/api/v1/payback", response_model=PaybackResponse)
    def payback_telemetry(response: Response) -> Response:
        api._no_store(response)

        def _build() -> dict[str, Any]:
            pb = _build_overview_payload(sanitized=False).get("payback")
            return pb if isinstance(pb, dict) else api.build_payback_payload(resolved_data_root)

        payload = _cached_subroute("payback", _build, include_freshness=True, stale_for=response)
        return prevalidated_json(payload, response)

    @router.get("/api/v1/events/latest")
    def events_latest(response: Response) -> dict[str, Any]:
        api._no_store(response)
        def _load_events() -> dict[str, Any]:
            evm = api._read_json(resolved_data_root / "hl_hyperevm_defi" / "snapshot.json")
            if isinstance(evm, dict) and not evm.get("observed_at_utc") and evm.get("observed_at_ms"):
                evm = {
                    **evm,
                    "observed_at_utc": datetime.fromtimestamp(
                        int(evm["observed_at_ms"]) / 1000.0, tz=timezone.utc
                    ).strftime("%Y-%m-%d %H:%M UTC"),
                }
            return {
                "onchain_events": api._read_json(resolved_data_root / "hl_onchain_events" / "latest_snapshot.json"),
                "hyperevm": evm,
            }
        return _cached_subroute("events_latest", _load_events)

    @router.get("/api/v1/attribution")
    def attribution(response: Response) -> dict[str, Any]:
        api._no_store(response)

        def _build_attr() -> dict[str, Any]:
            attr_doc = api._read_json(resolved_data_root / "hl_testnet_attribution" / "attribution.json")
            tn_risk = api._read_json(resolved_data_root / "hl_testnet_risk" / "latest.json")
            mm_sess = api._read_json(resolved_data_root / "hl_mm_testnet" / "summary.json") or api._read_json(
                resolved_data_root / "hl_mm_paper_queue" / "summary.json"
            )
            cal_path = resolved_data_root / "hl_mm_calibration" / "calibration.json"
            mm_cal = api._read_json(cal_path)
            cal_mtime_ms: int | None = None
            if cal_path.is_file():
                try:
                    cal_mtime_ms = int(cal_path.stat().st_mtime * 1000.0)
                except OSError:
                    cal_mtime_ms = None
            if isinstance(mm_sess, dict):
                mm_sess = {
                    **mm_sess,
                    "feature_health": api.build_mm_feature_health(
                        mm_sess,
                        calibration=mm_cal,
                        calibration_mtime_ms=cal_mtime_ms,
                    ),
                }
            tn_diag = api.build_testnet_alo_diagnostics(
                resolved_data_root,
                overview={"attribution": attr_doc, "testnet_risk": tn_risk},
            )
            if isinstance(attr_doc, dict):
                attr_doc = {
                    **attr_doc,
                    "diagnostics": {
                        "idle_reason": tn_diag.get("idle_reason"),
                        "perps_available_margin_usd": tn_diag.get("perps_available_margin_usd"),
                        "spot_usdc_trapped_usd": tn_diag.get("spot_usdc_trapped_usd"),
                        "worst_contributor_coin": tn_diag.get("worst_contributor_coin"),
                        "worst_contributor_share_of_loss_pct": tn_diag.get("worst_contributor_share_of_loss_pct"),
                        "illiquid_fills_gt_100bps_drift_count": tn_diag.get("illiquid_fills_gt_100bps_drift_count"),
                    },
                }
            return {
                "attribution": attr_doc,
                "testnet_audit_recent": api._read_testnet_audit_tail(resolved_data_root, limit=15),
                "testnet_risk": tn_risk,
                "mm_session": mm_sess,
                "mm_calibration": mm_cal,
            }

        return _cached_subroute("attribution", _build_attr)

    @router.get("/api/v1/scheduler/status")
    def scheduler_status(response: Response) -> dict[str, Any]:
        api._no_store(response)

        def _build_sched() -> dict[str, Any]:
            freshness = api.collect_artifact_freshness(resolved_data_root)
            ws = api._read_json(resolved_data_root / "hl_worker_status.json")
            if isinstance(ws, dict) and isinstance(ws.get("jobs"), list):
                ws = dict(ws)
                enriched_jobs: list[Any] = []
                for job in ws["jobs"]:
                    if isinstance(job, dict):
                        j_name = str(job.get("name") or "")
                        phase_sla = api.compute_job_phase_sla(job, freshness=freshness)
                        enriched_jobs.append(
                            {
                                **job,
                                "strategy_id": api.canonical_strategy_id(j_name),
                                "mode": api.strategy_mode(j_name),
                                **phase_sla,
                            }
                        )
                    else:
                        enriched_jobs.append(job)
                ws["jobs"] = enriched_jobs
            return {
                "build_info": dict(build_payload),
                "worker_status": ws,
                "artifact_freshness": freshness,
            }

        # This route renders the heartbeat itself, so the 15s status rewrite is a real input here.
        return _cached_subroute(
            "scheduler_status",
            _build_sched,
            include_freshness=True,
            freshness_bucket_s=30,
            include_worker_status=True,
        )

    @router.get("/api/v1/allora/status", response_model=AlloraStatusResponse)
    def allora_status(
        request: Request,
        response: Response,
        hours: float = Query(12.0, ge=1.0, le=72.0),
    ) -> Response:
        """Read-only Allora Forge worker on-chain and model status (TTL-cached, rate-limited)."""
        api._no_store(response)
        allora_rate_limiter.enforce(request)
        payload = build_allora_status_payload(resolved_data_root, hours=hours)
        return prevalidated_json(payload, response)
