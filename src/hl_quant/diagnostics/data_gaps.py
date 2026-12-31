"""Missing or stale inputs of the Doctor.

A check reads an absent ``state.json`` as an empty book and passes. This module names such inputs, so the
Doctor reports "not verified" instead of green when the worker or one job has stopped.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from hl_quant.common.io import dict_or_empty, read_json_safe
from hl_quant.common.portfolio_store import portfolio_store
from hl_quant.diagnostics.health_sla import (
    _ALL_PAPER_SLEEVE_FOLDERS,
    _CARRY_SLEEVE_FOLDERS,
    _MARKET_NEUTRAL_SLEEVES,
    _f,
)
from hl_quant.diagnostics.standards import _make_check

# Books tick at least hourly; the same 300 minutes as their artifact SLA in ``api.app.ARTIFACT_SLA_MINUTES``.
BOOK_MAX_AGE_MIN = 300.0
# The 15-minute risk probe; the same limit as the HLTestnetRiskProbeStale alert.
TESTNET_RISK_MAX_AGE_MIN = 45.0
# The fund's books tick hourly, so a book without a checkpoint for this long will not come back by itself.
FROZEN_BOOK_CRIT_HOURS = 3.0
# A tick held by the NAV guard keeps ``last_tick_ms`` and moves the other two.
_TS_KEYS = ("last_tick_ms", "last_risk_check_ms", "last_clamped_ms", "observed_at_ms")

_BOOKS = frozenset(sid for sid, _ in _ALL_PAPER_SLEEVE_FOLDERS)
# Sources whose absence makes a PASS of the invariant meaningless. INV-10 says itself when MM is off.
_INVARIANT_SOURCES: dict[str, frozenset[str]] = {
    "INV-01": frozenset({"autopilot"}),
    "INV-02": frozenset({"autopilot"}),
    "INV-03": frozenset({"autopilot"}),
    "INV-04": frozenset({"paper_books", *(sid for sid, _ in _CARRY_SLEEVE_FOLDERS)}),
    "INV-05": frozenset({"paper_books", "boros_paper"}),
    "INV-06": _BOOKS | {"paper_books"},
    "INV-07": frozenset({"paper_books", "micro_alpha_paper"}),
    "INV-08": frozenset({"paper_books", *_MARKET_NEUTRAL_SLEEVES}),
    "INV-11": _BOOKS | {"paper_books"},
    "INV-12": frozenset({"testnet_risk"}),
}


def _age_gap(doc: dict[str, Any], *, now_ms: int, max_age_min: float) -> str | None:
    """``"120.0h old"`` when the document is older than its limit; an undated document is not judged."""
    ts = max(_f(doc.get(key)) for key in _TS_KEYS)
    age_min = (now_ms - ts) / 60_000.0
    return f"{age_min / 60.0:.1f}h old" if ts > 0.0 and age_min > max_age_min else None


def find_data_gaps(
    data_root: Path, overview: dict[str, Any] | None, *, now_ms: int, has_trades: bool = False
) -> dict[str, str]:
    """Doctor inputs that are missing or older than their limit: ``{source: "missing" | "120.0h old"}``.

    A stale book counts only while the fund holds it or it has open positions, so a retired book does not
    warn for ever. ``risk_telemetry.stale_books`` of the fund's last tick counts until the book ticks again.
    A Testnet snapshot that was never written means paper-only mode, not a gap.
    """
    ov = overview or {}
    gaps: dict[str, str] = {}

    def _doc(key: str, path: Path) -> dict[str, Any]:
        return ov[key] if isinstance(ov.get(key), dict) else (read_json_safe(path) or {})

    fund = _doc("autopilot", portfolio_store(data_root).state)
    fund_gap = _age_gap(fund, now_ms=now_ms, max_age_min=BOOK_MAX_AGE_MIN) if fund else "missing"
    if fund_gap:
        gaps["autopilot"] = fund_gap
    held = {k for k, v in dict_or_empty(fund.get("sleeve_allocations_usd")).items() if _f(v) > 1.0}
    books = {sid: _doc(sid, data_root / folder / "state.json") for sid, folder in _ALL_PAPER_SLEEVE_FOLDERS}
    if not has_trades and not any(books.values()):
        gaps["paper_books"] = "missing"
    for sid, doc in books.items():
        if not doc:
            if sid in held and "paper_books" not in gaps:
                gaps[sid] = "missing"
        elif sid in held or doc.get("positions") or doc.get("settlement_positions"):
            gap = _age_gap(doc, now_ms=now_ms, max_age_min=BOOK_MAX_AGE_MIN)
            if gap:
                gaps[sid] = gap
    # The fund's own mark goes by the full tick of a book, which the carry risk monitor's rewrites hide from the age above.
    for sid, mark in dict_or_empty(dict_or_empty(fund.get("risk_telemetry")).get("stale_books")).items():
        ticked, doc = _f(dict_or_empty(mark).get("last_tick_ms")), books.get(sid) or {}
        if sid not in gaps and max(_f(doc.get("last_tick_ms")), _f(doc.get("last_clamped_ms"))) <= ticked:
            gaps[sid] = f"{(now_ms - ticked) / 3_600_000.0:.1f}h old"
    for sid, mark in _frozen_books(fund).items():
        gaps.setdefault(sid, f"frozen ({mark.get('reason')})")
    tn_risk = _doc("testnet_risk", data_root / "hl_testnet_risk" / "latest.json")
    tn_gap = _age_gap(tn_risk, now_ms=now_ms, max_age_min=TESTNET_RISK_MAX_AGE_MIN)
    if tn_gap:
        gaps["testnet_risk"] = tn_gap
    return gaps


def _frozen_books(fund: dict[str, Any]) -> dict[str, dict[str, Any]]:
    marks = dict_or_empty(dict_or_empty(fund.get("risk_telemetry")).get("frozen_books"))
    return {str(sid): dict_or_empty(mark) for sid, mark in marks.items()}


def frozen_book_checks(data_root: Path, overview: dict[str, Any] | None, *, now_ms: int) -> list[dict[str, Any]]:
    """One row while the live fund holds a book at its last equity because its checkpoint is gone or unusable.

    The fund ticks on, so no job fails for it. A write in progress is over by the next tick; after
    ``FROZEN_BOOK_CRIT_HOURS`` somebody has to restore the file or start the book again.
    """
    fund = dict_or_empty((overview or {}).get("autopilot")) or read_json_safe(portfolio_store(data_root).state) or {}
    frozen = {sid: {**mark, "hours": round((now_ms - _f(mark.get("since_ms"))) / 3_600_000.0, 1)} for sid, mark in _frozen_books(fund).items()}
    if not frozen:
        return []
    longest = max(mark["hours"] for mark in frozen.values())
    return [
        _make_check(
            "FUND_BOOK_FROZEN",
            category="data_quality",
            status="CRIT" if longest >= FROZEN_BOOK_CRIT_HOURS else "WARN",
            summary="The fund holds a book at its last equity and does not trade it: "
            + ", ".join(f"{sid} ({mark.get('reason')}, {mark['hours']:.1f}h)" for sid, mark in frozen.items()),
            metric_value=longest,
            threshold=FROZEN_BOOK_CRIT_HOURS,
            affected_strategies=sorted(frozen),
            hint="Restore state.json of the book from a backup, or delete its folder to start the book again.",
            evidence={"frozen_books": frozen},
        )
    ]


def describe_data_gaps(gaps: dict[str, str]) -> str:
    return "Not verified, no current data: " + ", ".join(f"{source} {gap}" for source, gap in gaps.items())


def unverified_checks(data_gaps: dict[str, str], invariants: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """WARN rows for what the Doctor could not verify. Alerts watch ``checks``, not the status of an invariant."""
    rows: list[dict[str, Any]] = []
    if data_gaps:
        rows.append(
            _make_check(
                "DATA_FRESHNESS",
                category="data_quality",
                status="WARN",
                summary=describe_data_gaps(data_gaps),
                metric_value=len(data_gaps),
                threshold=0,
                affected_strategies=sorted(data_gaps),
                hint="Check the worker jobs that write these artifacts before trusting the other checks.",
                evidence={"data_gaps": data_gaps},
            )
        )
    failed = {inv["id"]: inv["evidence"]["check_error"] for inv in invariants if "check_error" in dict_or_empty(inv.get("evidence"))}
    if failed:
        # A violation this invariant used to report is silent now, and its own critical alert resolves itself.
        rows.append(
            _make_check(
                "INVARIANT_CHECK_ERROR",
                category="data_quality",
                status="WARN",
                summary="Not verified, the check itself failed: " + ", ".join(f"{i} {error}" for i, error in failed.items()),
                metric_value=len(failed),
                threshold=0,
                affected_strategies=[],
                hint="Check the hl-backend log for 'degraded diagnostics.invariants' and fix the record that breaks the check.",
                evidence={"failed_checks": failed},
            )
        )
    return rows


def mark_unverified(invariants: list[dict[str, Any]], gaps: dict[str, str], *, testnet_enforced: bool) -> None:
    """Turn a PASS computed from a missing or stale source into UNKNOWN (severity ``warning``)."""
    for inv in invariants:
        if inv["status"] != "PASS" or (inv["id"] == "INV-12" and not testnet_enforced):
            continue
        needed = _INVARIANT_SOURCES.get(inv["id"], frozenset())
        missing = {source: gap for source, gap in gaps.items() if source in needed}
        if missing:
            inv.update(
                status="UNKNOWN",
                severity="warning",
                message=describe_data_gaps(missing),
                evidence={**inv["evidence"], "data_gaps": missing},
            )


__all__ = ["describe_data_gaps", "find_data_gaps", "frozen_book_checks", "mark_unverified"]
