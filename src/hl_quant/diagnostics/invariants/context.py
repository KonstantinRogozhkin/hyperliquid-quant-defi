"""Inputs shared by the system invariants of one Doctor run.

:func:`build_invariant_context` reads them once. The context is frozen, and a check never writes into the
documents it holds. The ``cached_property`` views are read by the first check that needs them, so a run touches
the files in the order of ``INVARIANT_CHECKS``.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from functools import cached_property
from pathlib import Path
from typing import Any

from hl_quant.common.io import dict_or_empty, read_json_safe
from hl_quant.common.portfolio_store import portfolio_store
from hl_quant.diagnostics.health_sla import (
    _CARRY_SLEEVE_FOLDERS,
    _f,
    build_mm_feature_health,
    build_testnet_alo_diagnostics,
)
from hl_quant.diagnostics.standards import (
    canonical_strategy_id,
    resolve_deploy_epoch,
    resolve_tier0_benchmark_apr,
    resolve_window_cutoff_ms,
)
from hl_quant.domain.mm_universe import is_mm_idle


@dataclass(frozen=True)
class CarryBooks:
    """``overview`` completed with the ledgers of the carry sleeves, and the start of each carry-forward."""

    overview: dict[str, Any]
    starts: dict[str, int]


@dataclass(frozen=True)
class MmSession:
    """The market-making session and its calibration health (INV-09, INV-10)."""

    summary: dict[str, Any]
    feature_health: dict[str, Any]
    idle: bool

    @property
    def has_coins(self) -> bool:
        return bool(isinstance(self.summary.get("summaries"), dict) and self.summary["summaries"])


@dataclass(frozen=True)
class TestnetAlo:
    """Testnet execution diagnostics; ``enforced`` when the executor is expected to trade (INV-12)."""

    diagnostics: dict[str, Any]
    enforced: bool


@dataclass(frozen=True)
class InvariantContext:
    """Read-only inputs of the checks. ``cutoff_ms`` is the start of ``window`` (0: the whole history)."""

    data_root: Path
    window: str
    cutoff_ms: int
    now_ms: int
    tier0_apr: float
    overview: dict[str, Any]
    analytics: dict[str, Any] | None
    attribution: dict[str, Any]
    fund_state: dict[str, Any]
    has_trades: bool
    open_trades: list[dict[str, Any]]
    closed_by_strat: dict[str, list[dict[str, Any]]]
    closed_by_strat_itd: dict[str, list[dict[str, Any]]]

    @cached_property
    def carry_books(self) -> CarryBooks:
        """Each carry ledger is read once for both the open book and the entry-time boundary."""
        data_root, eff_now_ms = self.data_root, self.now_ms
        ov = dict(self.overview)
        carry_starts: dict[str, int] = {}
        for sid, folder in _CARRY_SLEEVE_FOLDERS:
            if not isinstance(ov.get(sid), dict):
                ov[sid] = read_json_safe(data_root / folder / "state.json") or {}
            start = int(_f(dict_or_empty(ov[sid].get("carry_forward")).get("start_ms")))
            if 0 < start <= eff_now_ms:
                carry_starts[sid] = start
        return CarryBooks(overview=ov, starts=carry_starts)

    @cached_property
    def mm(self) -> MmSession:
        return _load_mm_session(self.data_root, self.carry_books.overview, now_ms=self.now_ms)

    @cached_property
    def testnet(self) -> TestnetAlo:
        tn_diag = build_testnet_alo_diagnostics(self.data_root, overview=self.carry_books.overview, now_ms=self.now_ms)
        tn_enforced = bool(
            tn_diag["testnet_execution_enabled"]
            or (not tn_diag["explicitly_disabled"] and tn_diag["idle_reason"] == "perps_margin_zero_all_usdc_in_spot")
        )
        return TestnetAlo(diagnostics=tn_diag, enforced=tn_enforced)


def _load_mm_session(data_root: Path, ov: dict[str, Any], *, now_ms: int) -> MmSession:
    mm_sess = (
        ov["mm_paper_queue"]
        if isinstance(ov.get("mm_paper_queue"), dict)
        else (
            ov["mm_session"]
            if isinstance(ov.get("mm_session"), dict)
            else (
                read_json_safe(data_root / "hl_mm_paper_queue" / "summary.json")
                or read_json_safe(data_root / "hl_mm_testnet" / "summary.json")
                or {}
            )
        )
    )
    cal_path = data_root / "hl_mm_calibration" / "calibration.json"
    cal_doc = ov["mm_calibration"] if isinstance(ov.get("mm_calibration"), dict) else (read_json_safe(cal_path) or {})
    cal_mtime_ms: int | None = None
    try:
        if cal_path.is_file():
            cal_mtime_ms = int(cal_path.stat().st_mtime * 1000.0)
    except OSError:
        cal_mtime_ms = None

    feat_health = build_mm_feature_health(
        mm_sess,
        calibration=cal_doc,
        calibration_mtime_ms=cal_mtime_ms,
        now_ms=now_ms,
    )
    has_mm_sums = bool(isinstance(mm_sess.get("summaries"), dict) and mm_sess["summaries"])
    mm_idle = has_mm_sums and is_mm_idle(mm_sess)  # nothing is quoted, so there is nothing to calibrate or to score
    return MmSession(summary=mm_sess, feature_health=feat_health, idle=mm_idle)


def build_invariant_context(
    data_root: Path,
    *,
    window: str,
    build_sha: str | None,
    built_at: str | None,
    epoch_id: str | None,
    overview: dict[str, Any] | None,
    analytics: dict[str, Any] | None,
    trades_payload: dict[str, Any] | None,
    autopilot_attr: dict[str, Any] | None,
    now_ms: int | None,
) -> InvariantContext:
    """Resolve the window and Tier-0 rate, then load the attribution and trades the caller did not pass."""
    eff_now_ms = int(now_ms if now_ms and now_ms > 0 else datetime.now(tz=timezone.utc).timestamp() * 1000.0)
    ov = overview or {}
    deploy_epoch = resolve_deploy_epoch(data_root, build_sha=build_sha, built_at=built_at, epoch_id=epoch_id)
    norm_window, cutoff_ms = resolve_window_cutoff_ms(window, now_ms=eff_now_ms, deploy_epoch=deploy_epoch)
    tier0_apr = resolve_tier0_benchmark_apr(data_root, overview=ov)

    # Load Autopilot attribution (or reuse passed)
    ap_attr = autopilot_attr
    if not isinstance(ap_attr, dict):
        from hl_quant.diagnostics.telemetry.attribution import build_autopilot_attribution_payload

        ap_attr = build_autopilot_attribution_payload(
            data_root,
            overview=ov,
            analytics=analytics,
            window=norm_window,
            now_ms=eff_now_ms,
            build_sha=build_sha,
            built_at=built_at,
            epoch_id=epoch_id,
        )
    ap_state = (
        ov["autopilot"]
        if isinstance(ov.get("autopilot"), dict)
        else (read_json_safe(portfolio_store(data_root).state) or {})
    )

    if not isinstance(trades_payload, dict) or not isinstance(trades_payload.get("trades"), list):
        from hl_quant.diagnostics.telemetry.trade_extraction import _diagnostic_trade_rows

        trades_payload = {"trades": _diagnostic_trade_rows(data_root, tier0_apr, ov)}

    closed_by_strat: dict[str, list[dict[str, Any]]] = {}
    closed_by_strat_itd: dict[str, list[dict[str, Any]]] = {}
    open_trades: list[dict[str, Any]] = []
    for trade in trades_payload["trades"]:
        if not isinstance(trade, dict):
            continue
        if str(trade.get("status", "closed")).lower() == "open":
            open_trades.append(trade)
            continue
        sid = canonical_strategy_id(trade.get("strategy_id") or trade.get("strategy"))
        if sid:
            closed_by_strat_itd.setdefault(sid, []).append(trade)
            if cutoff_ms <= 0 or int(_f(trade.get("closed_at_ms") or trade.get("opened_at_ms"))) >= cutoff_ms:
                closed_by_strat.setdefault(sid, []).append(trade)

    return InvariantContext(
        data_root=data_root,
        window=norm_window,
        cutoff_ms=cutoff_ms,
        now_ms=eff_now_ms,
        tier0_apr=tier0_apr,
        overview=ov,
        analytics=analytics,
        attribution=ap_attr,
        fund_state=ap_state,
        has_trades=bool(trades_payload["trades"]),
        open_trades=open_trades,
        closed_by_strat=closed_by_strat,
        closed_by_strat_itd=closed_by_strat_itd,
    )
