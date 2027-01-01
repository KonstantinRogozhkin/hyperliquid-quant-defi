"""Startup bootstrap: seed missing or degraded read-only snapshots before the dashboard reads them."""

from __future__ import annotations

import json
import math
from pathlib import Path

from hl_quant.common.portfolio_store import portfolio_store
from hl_quant.common.run_triggers import RUN_TRIGGER_BOOTSTRAP
from hl_quant.scheduling.base import SchedulerBase
from hl_quant.scheduling.specs import JobSpec


class BootstrapMixin(SchedulerBase):
    """Sentinel artifacts per job and the dependency-ordered startup seeding."""

    def _bootstrap_sentinel_for(self, job_name: str) -> Path | None:
        sentinels = {
            "onchain_events": self.paper_dir / "hl_onchain_events" / "latest_snapshot.json",
            "metamodel_paper": self.paper_dir / "hl_metamodel" / "state.json",
            "cross_dex_paper": self.paper_dir / "hl_cross_dex_paper" / "state.json",
            "cex_dex_paper": self.paper_dir / "hl_cex_dex_paper" / "state.json",
            "stat_arb_paper": self.paper_dir / "hl_stat_arb_paper" / "state.json",
            "frontier_persistence": self.paper_dir / "hl_frontier_history" / "latest_summary.json",
            "hip3_paper": self.paper_dir / "hl_hip3_paper" / "state.json",
            "spot_perp_paper": self.paper_dir / "hl_spot_perp_paper" / "state.json",
            "autopilot_allocator": portfolio_store(self.paper_dir).state,
            "hlp_delta_hedge": self.paper_dir / "hl_hlp_hedge" / "snapshot.json",
            "cross_dex_scan": self.paper_dir / "hl_cross_dex_v2" / "opportunities.parquet",
            "hyperevm_defi_scan": self.paper_dir / "hl_hyperevm_defi" / "snapshot.json",
            "liq_funding_alpha": self.paper_dir / "hl_liq_funding_alpha" / "snapshot.json",
            "mm_calibration": self.paper_dir / "hl_mm_calibration" / "calibration.json",
            "mm_paper_queue": self.paper_dir / "hl_mm_paper_queue" / "summary.json",
            "settlement_study": self.paper_dir / "hl_funding_settlement_study" / "stats.parquet",
            "testnet_attribution": self.paper_dir / "hl_testnet_attribution" / "attribution.json",
            "testnet_risk_probe": self.paper_dir / "hl_testnet_risk" / "latest.json",
            "testnet_reconciliation": self.paper_dir / "hl_reconciliation" / "latest.json",
            "boros_paper": self.paper_dir / "hl_boros_paper" / "state.json",
            "micro_alpha_paper": self.paper_dir / "hl_micro_alpha_paper" / "state.json",
            "xsec_alpha_paper": self.paper_dir / "hl_xsec_alpha_paper" / "state.json",
            "xs_funding_shock_paper": self.paper_dir / "hl_xs_funding_shock_paper" / "state.json",
            "xs_session_vol_paper": self.paper_dir / "hl_xs_session_vol_paper" / "state.json",
            "xs_clv_pressure_paper": self.paper_dir / "hl_xs_clv_pressure_paper" / "state.json",
            "xs_funding_vr_paper": self.paper_dir / "hl_xs_funding_vr_paper" / "state.json",
            "listing_short_paper": self.paper_dir / "hl_listing_short_paper" / "state.json",
            "promoted_alpha_pool_paper": self.paper_dir / "hl_promoted_alpha_pool_paper" / "state.json",
            "xs_meta_combiner": self.paper_dir / "hl_xs_meta_combiner" / "state.json",
            "nmr_hedge_paper": self.paper_dir / "hl_nmr_hedge" / "state.json",
            "nmr_hedge_v3_paper": self.paper_dir / "hl_nmr_hedge_v3" / "state.json",
            "nmr_hedge_v3_grid_paper": self.paper_dir / "hl_nmr_hedge_v3_grid" / "state.json",
            "data_backup": self.paper_dir / "hl_data_backup" / "latest.json",
        }
        return sentinels.get(job_name)

    def _bootstrap_needs_refresh(self, job_name: str, sentinel: Path) -> bool:
        """Return True when an existing read-only artifact is degraded or missing current schema fields."""
        try:
            if job_name == "settlement_study":
                attempt_path = sentinel.parent / "last_attempt.json"
                if attempt_path.is_file():
                    attempt = json.loads(attempt_path.read_text(encoding="utf-8"))
                    if not isinstance(attempt, dict) or bool(attempt.get("degraded")):
                        return True
                    req_a = int(attempt.get("coins_requested") or 0)
                    col_a = int(attempt.get("coins_collected") or 0)
                    if req_a > 0 and col_a < int(math.ceil(0.8 * req_a)):
                        return True
                meta_path = sentinel.parent / "meta.json"
                if not meta_path.is_file():
                    return True
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                if not isinstance(meta, dict):
                    return True
                if bool(meta.get("degraded")):
                    return True
                req = int(meta.get("coins_requested") or 0)
                col = int(meta.get("coins_collected") or 0)
                if req > 0 and col < int(math.ceil(0.8 * req)):
                    return True
                from pyarrow.parquet import ParquetFile

                with ParquetFile(sentinel) as stats:
                    required = {"net_t_stat_clustered", "fdr_pass"}
                    return stats.metadata.num_rows == 0 or not required.issubset(stats.schema_arrow.names)
            elif job_name == "testnet_attribution":
                doc = json.loads(sentinel.read_text(encoding="utf-8"))
                if (
                    not isinstance(doc, dict)
                    or "observed_at_utc" not in doc
                    or "net_external_flow_usd" not in doc
                ):
                    return True
            elif job_name == "autopilot_allocator":
                doc = json.loads(sentinel.read_text(encoding="utf-8"))
                if not isinstance(doc, dict):
                    return True
                if not doc.get("perf_fee_migrated_v2") and float(doc.get("cum_perf_fee_usd") or 0.0) > 0.0:
                    return True
            elif job_name == "mm_calibration":
                doc = json.loads(sentinel.read_text(encoding="utf-8"))
                if not isinstance(doc, dict) or not doc:
                    return True
                if any(not isinstance(v, dict) or "calibration_ok" not in v for v in doc.values()):
                    return True
            elif job_name == "frontier_persistence":
                boros_path = self.paper_dir / "hl_boros" / "snapshot.json"
                if boros_path.is_file():
                    bdoc = json.loads(boros_path.read_text(encoding="utf-8"))
                    mkts = bdoc.get("markets") if isinstance(bdoc, dict) else None
                    if not isinstance(mkts, list) or (mkts and "collateral_symbol" not in mkts[0]):
                        return True
            elif job_name == "testnet_reconciliation":
                doc = json.loads(sentinel.read_text(encoding="utf-8"))
                if not isinstance(doc, dict) or doc.get("ok") is False:
                    return True
        except Exception:
            return True
        return False

    def run_bootstrap_readonly(self) -> None:
        """Seed missing or degraded read-only snapshots on startup so every dashboard tab is healthy."""
        slow_studies = {"mm_calibration", "settlement_study", "data_backup"}
        fast_jobs: list[JobSpec] = []
        heavy_jobs: list[JobSpec] = []
        for job in self.jobs:
            if not (job.bootstrap_eligible and job.readonly):
                continue
            enabled, _ = job.is_enabled()
            if not enabled:
                continue
            sentinel = self._bootstrap_sentinel_for(job.name)
            needs_seed = sentinel is None or not sentinel.is_file() or self._bootstrap_needs_refresh(job.name, sentinel)
            if not needs_seed:
                continue
            if job.name in slow_studies:
                heavy_jobs.append(job)
            else:
                fast_jobs.append(job)
        fast_jobs.sort(key=lambda j: self._dependency_depth(j.name))
        all_jobs = [*fast_jobs, *heavy_jobs]
        if not all_jobs:
            return
        fast_names = {j.name for j in fast_jobs}
        # Reserve (not "queue") the fast seeds: pool dependents wait for an unseeded upstream, but the
        # reservation ends with the first healthy run of it (pool or bootstrap), see ``run_job``.
        with self._status_lock:
            self._bootstrap_reserved.update(fast_names)
        names = ", ".join(j.name for j in all_jobs)
        print(f"[hl-worker] seeding missing/degraded read-only snapshots: {names}", flush=True)
        for idx, job in enumerate(all_jobs):
            if self._stop_event.is_set():
                with self._status_lock:
                    self._bootstrap_reserved.difference_update(rem.name for rem in all_jobs[idx:])
                break
            try:
                sentinel = self._bootstrap_sentinel_for(job.name)
                still_needed = (
                    sentinel is None
                    or not sentinel.is_file()
                    or self._bootstrap_needs_refresh(job.name, sentinel)
                )
                if still_needed:
                    self.run_job(job, trigger=RUN_TRIGGER_BOOTSTRAP)
            finally:
                if job.name in fast_names:
                    with self._status_lock:
                        self._bootstrap_reserved.discard(job.name)
