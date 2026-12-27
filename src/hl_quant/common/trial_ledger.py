"""Append-only journal of every alpha trial, across research sessions.

A Sharpe ratio means nothing without the number of things that were tried to get it. Each checked variant is one
line, the rejected ones included; :func:`summarize` then deflates every trial by the size of the whole journal.

* The journal is local (``.neira/research-cache/trials.jsonl``) and shared by all worktrees of the checkout:
  research runs in throwaway worktrees, a journal inside one would be deleted with it.
* It is never rotated or rewritten. Repeating the same check (same code, config, days and returns) adds nothing;
  another window, coin or data period is another trial.
* Statistics are computed from the daily net returns, not typed in. DSR and q-values are not stored: they change with
  every new trial, so :func:`summarize` computes them for the journal as it is now.
* Families (:mod:`hl_quant.common.ast_novelty`) only group the listing. Thirty pairs of one template stay thirty
  trials.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import statistics
from typing import Any

import numpy as np
import pandas as pd

from hl_quant.common.ast_novelty import TEMPLATE_DISTANCE, ast_complexity, ast_distance, cluster_families, family_id
from hl_quant.common.jsonl_log import append_jsonl, jsonl_lock
from hl_quant.common.multiple_testing import (
    bh_adjusted_q_values,
    daily_return_stats,
    deflated_sharpe_from_stats,
    sharpe_sampling_std,
)

RETURN_CLASSES = ("A", "B", "C", "D", "E", "F")  # hl-alpha-research-protocol, section 3
VENUE_SCOPES = ("hl_live_pool_8feat", "forward_paper_external", "v5_overlay")
VERDICTS = ("keep", "refine", "drop")
DSR_PASS = 0.95
FDR_Q = 0.10
_MIN_TRIALS_FOR_SPREAD = 10  # fewer Sharpe ratios say nothing about their own spread
_LEDGER = Path(".neira") / "research-cache" / "trials.jsonl"
_HOUR_MS = 3_600_000


@dataclass(frozen=True, slots=True, kw_only=True)
class Trial:
    """One checked variant. Returns are fractions, Sharpe and APR annualised; ``None`` means not measured."""

    trial_id: str
    ts_utc: str
    session_id: str
    return_class: str
    mechanism: str
    variant: str
    venue_scope: str
    code_sha256: str | None
    config_sha256: str | None
    template_family_id: str
    nearest_ast_ref: str | None
    nearest_ast_distance: float | None
    ast_complexity: int | None
    first_day: str | None
    last_day: str | None
    n_days: int
    net_sharpe_ann: float | None
    net_apr: float | None
    max_dd: float | None
    skew: float | None
    kurtosis: float | None
    p_value: float | None
    fund_delta_sharpe: float | None
    verdict: str


def default_ledger_path(repo_root: Path) -> Path:
    """The journal of the main checkout, also when ``repo_root`` is one of its git worktrees."""
    git = repo_root / ".git"
    if git.is_file():
        git_dir = (repo_root / git.read_text(encoding="utf-8").removeprefix("gitdir:").strip()).resolve()
        if git_dir.parent.name == "worktrees":
            return git_dir.parents[2] / _LEDGER
    return repo_root / _LEDGER


def load_daily_returns(path: Path) -> pd.Series:
    """Daily net returns from a file, compounded per UTC day and indexed by it.

    Accepts the ``.npz`` written by ``run_hl_neutral_sandbox.py evaluate --save-series``, or a ``.parquet`` / ``.csv``
    with a ``ret`` column and either ``hour_ms`` (hourly bars) or ``day``. UTC days without all 24 hours are left out.
    Calendar days missing between two ``day`` rows are zero returns: a book of equity perps earns nothing on a
    weekend, and skipping those days would annualise 252 of them as if they were 365.
    """
    if path.suffix == ".npz":
        with np.load(path, allow_pickle=False) as data:
            frame = pd.DataFrame({"hour_ms": data["hours_ms"], "ret": data["returns"].astype(float)})
    else:
        frame = pd.read_csv(path) if path.suffix == ".csv" else pd.read_parquet(path)
    if "ret" not in frame or not {"hour_ms", "day"} & set(frame.columns):
        raise ValueError(f"{path.name}: expected a 'ret' column and 'hour_ms' or 'day'")
    key = "hour_ms" if "hour_ms" in frame else "day"
    if frame[key].duplicated().any():
        raise ValueError(f"{path.name}: repeated {key} values; pass one series per book, not asset x day rows")
    if not np.isfinite(frame["ret"].to_numpy(dtype=float)).all():  # a sum over the day would hide the missing hours
        raise ValueError(f"{path.name}: missing or non-finite returns")
    stamps = pd.to_datetime(frame["day"], utc=True) if key == "day" else pd.to_datetime(frame[key], unit="ms", utc=True)
    days = pd.DatetimeIndex(stamps).normalize()
    returns = pd.Series(frame["ret"].to_numpy(dtype=float), index=days).sort_index()
    if key == "day":
        return returns.asfreq("D", fill_value=0.0)
    by_day = (1.0 + returns).groupby(level=0)
    return (by_day.prod() - 1.0)[by_day.size() == 24]


def read_trials(path: Path) -> tuple[list[dict[str, Any]], int]:
    """All journal records and the number of unreadable lines (each of them was a trial too)."""
    records: list[dict[str, Any]] = []
    unreadable = 0
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except ValueError:
                record = None
            if isinstance(record, dict) and record.get("trial_id"):
                records.append(record)
            else:
                unreadable += 1
    return records, unreadable


def _sha256(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _sources_dir(path: Path) -> Path:
    return path.with_name(f"{path.stem}_sources")


def _nearest(source: str, others: Mapping[str, str]) -> tuple[str | None, float | None]:
    distances = {name: d for name, other in others.items() if (d := ast_distance(source, other)) is not None}
    best = min(distances, key=distances.__getitem__, default=None)
    return best, None if best is None else distances[best]


def record_trial(
    path: Path,
    *,
    session_id: str,
    return_class: str,
    mechanism: str,
    variant: str,
    venue_scope: str,
    verdict: str,
    daily_net_returns: pd.Series | None = None,
    source: str | None = None,
    config: Mapping[str, Any] | None = None,
    fund_delta_sharpe: float | None = None,
    known_sources: Mapping[str, str] | None = None,
    now: datetime | None = None,
) -> tuple[dict[str, Any], bool]:
    """Append one trial; returns ``(record, added)``, with ``added=False`` when this exact check is already there.

    ``daily_net_returns`` is indexed by day, as :func:`load_daily_returns` returns it: the same returns over other days
    are another trial. ``source`` is the strategy text (kept next to the journal, later trials are compared with it) and
    ``known_sources`` adds other sources to compare with, such as the promoted registry. A variant dropped before it
    had a return series is recorded without ``daily_net_returns`` and still counts as a trial.
    """
    for name, value, allowed in (
        ("return_class", return_class, RETURN_CLASSES),
        ("venue_scope", venue_scope, VENUE_SCOPES),
        ("verdict", verdict, VERDICTS),
    ):
        if value not in allowed:
            raise ValueError(f"{name} must be one of {', '.join(allowed)}; got {value!r}")
    if not session_id.strip() or not mechanism.strip() or not variant.strip():
        raise ValueError("session_id, mechanism and variant must not be empty")

    days: list[str] = []
    returns = stats = None
    if daily_net_returns is not None:
        if not isinstance(daily_net_returns.index, pd.DatetimeIndex):
            raise ValueError("daily_net_returns must be indexed by day")
        days = list(daily_net_returns.index.strftime("%Y-%m-%d"))
        if len(set(days)) != len(days):
            raise ValueError("daily_net_returns must have one value per day")
        returns = daily_net_returns.to_numpy(dtype=np.float64)
        stats = daily_return_stats(returns)
    code_sha = None if source is None else _sha256(source.encode("utf-8"))
    config_sha = (
        None if config is None else _sha256(json.dumps(config, sort_keys=True, separators=(",", ":")).encode("utf-8"))
    )
    returns_sha = None if returns is None else _sha256(",".join(days).encode("utf-8") + returns.tobytes())
    identity = [return_class, mechanism, variant, venue_scope, code_sha, config_sha, returns_sha]
    trial_id = _sha256(json.dumps(identity).encode("utf-8"))[:16]

    with jsonl_lock(path):
        records, _ = read_trials(path)
        for record in records:
            if record["trial_id"] == trial_id:
                return record, False

        nearest_ref = nearest_distance = None
        family = "mech_" + _sha256(f"{return_class}:{mechanism.strip().lower()}".encode())[:12]
        if source is not None and ast_complexity(source) is not None:
            journal = {
                r["trial_id"]: f.read_text(encoding="utf-8")
                for r in records
                if r.get("code_sha256") and (f := _sources_dir(path) / f"{r['code_sha256']}.py").is_file()
            }
            registry = dict(known_sources or {})
            ref, distance = _nearest(source, journal)
            other_ref, other_distance = _nearest(source, registry)
            if ref is not None and distance is not None and distance < TEMPLATE_DISTANCE:
                family = next(r["template_family_id"] for r in records if r["trial_id"] == ref)
            elif other_ref is not None and other_distance is not None and other_distance < TEMPLATE_DISTANCE:
                family = family_id(registry[other_ref])
            else:
                family = family_id(source)
            candidates = [(d, r) for d, r in ((distance, ref), (other_distance, other_ref)) if d is not None]
            if candidates:
                nearest_distance, nearest_ref = min(candidates, key=lambda c: c[0])

        trial = Trial(
            trial_id=trial_id,
            ts_utc=(now or datetime.now(timezone.utc)).astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            session_id=session_id,
            return_class=return_class,
            mechanism=mechanism,
            variant=variant,
            venue_scope=venue_scope,
            code_sha256=code_sha,
            config_sha256=config_sha,
            template_family_id=family,
            nearest_ast_ref=nearest_ref,
            nearest_ast_distance=None if nearest_distance is None else round(nearest_distance, 4),
            ast_complexity=None if source is None else ast_complexity(source),
            first_day=days[0] if days else None,
            last_day=days[-1] if days else None,
            n_days=len(days),
            net_sharpe_ann=stats and stats.sharpe_ann,
            net_apr=stats and stats.apr,
            max_dd=stats and stats.max_dd,
            skew=stats and stats.skew,
            kurtosis=stats and stats.kurtosis,
            p_value=stats and stats.p_value,
            fund_delta_sharpe=fund_delta_sharpe,
            verdict=verdict,
        )
        record = asdict(trial)
        if source is not None and code_sha is not None:
            stored = _sources_dir(path) / f"{code_sha}.py"
            if not stored.is_file():
                stored.parent.mkdir(parents=True, exist_ok=True)
                stored.write_text(source, encoding="utf-8")
        append_jsonl(path, [record], max_bytes=0, fsync=True)
    return record, True


def summarize(records: Sequence[Mapping[str, Any]], *, unreadable: int = 0) -> dict[str, Any]:
    """DSR and BH q-value of every trial against the whole journal, with counts per class and template family.

    The spread of Sharpe ratios in the DSR is the one measured across the journal, but never less than pure noise
    shows over the same number of days: thirty near-copies agree with each other, that is not skill.
    """
    n_trials = len(records) + unreadable
    sharpes = [float(r["net_sharpe_ann"]) for r in records if r.get("net_sharpe_ann") is not None]
    spread = statistics.stdev(sharpes) if len(sharpes) >= _MIN_TRIALS_FOR_SPREAD else 0.0
    p_values = [1.0 if r.get("p_value") is None else float(r["p_value"]) for r in records]
    q_values = bh_adjusted_q_values(p_values + [1.0] * unreadable)
    per_session = Counter(r["session_id"] for r in records)

    trials: list[dict[str, Any]] = []
    for record, q in zip(records, q_values, strict=False):  # q_values also covers the unreadable lines
        dsr = None
        if record.get("net_sharpe_ann") is not None:
            dsr = deflated_sharpe_from_stats(
                sharpe_ann=record["net_sharpe_ann"],
                n_days=record["n_days"],
                skew=record["skew"],
                kurtosis=record["kurtosis"],
                n_trials=n_trials,
                sr_trials_std=max(spread, sharpe_sampling_std(record["n_days"])),
            )
        trials.append(
            {
                **record,
                "session_n_trials": per_session[record["session_id"]],
                "dsr": dsr,
                "bh_q_value": q,
                "significant": dsr is not None and dsr >= DSR_PASS and q <= FDR_Q,
            }
        )
    trials.sort(key=lambda t: -1.0 if t["dsr"] is None else t["dsr"], reverse=True)

    return {
        "n_trials": n_trials,
        "unreadable_lines": unreadable,
        "sessions": len(per_session),
        "sr_trials_std": spread or None,
        "significant": sum(t["significant"] for t in trials),
        "by_return_class": _group(trials, "return_class"),
        "by_family": _group(trials, "template_family_id"),
        "trials": trials,
    }


def _group(trials: Sequence[Mapping[str, Any]], key: str) -> list[dict[str, Any]]:
    """One row per value of ``key``, largest group first. ``trials`` come sorted by DSR, best first."""
    groups: dict[str, list[Mapping[str, Any]]] = {}
    for trial in trials:
        groups.setdefault(trial[key], []).append(trial)
    rows = [
        {
            key: value,
            "trials": len(group),
            "families": len({t["template_family_id"] for t in group}),
            "mechanisms": sorted({t["mechanism"] for t in group}),
            **{verdict: sum(t["verdict"] == verdict for t in group) for verdict in VERDICTS},
            "best_trial_id": group[0]["trial_id"],
            "best_dsr": group[0]["dsr"],
        }
        for value, group in groups.items()
    ]
    return sorted(rows, key=lambda row: (-row["trials"], row[key]))


def registry_sources(registry_dir: Path) -> tuple[dict[str, str], set[str]]:
    """``(public_id -> source, active ids)`` of the promoted registry, in promotion order. Read-only."""
    models = json.loads((registry_dir / "registry.json").read_text(encoding="utf-8"))["models"]
    ordered = sorted(models, key=lambda m: (str(m.get("promoted_at_utc") or ""), m["public_id"]))
    sources = {
        m["public_id"]: file.read_text(encoding="utf-8")
        for m in ordered
        if (file := registry_dir / "models" / m["public_id"] / "strategy.py").is_file()
    }
    return sources, {m["public_id"] for m in models if m.get("status") == "active"}


def audit_registry(registry_dir: Path) -> dict[str, Any]:
    """How many templates stand behind the promoted models. Reads the registry, changes nothing."""
    sources, active = registry_sources(registry_dir)
    families = cluster_families(sources)
    members: dict[str, list[str]] = {}
    for public_id, family in families.items():
        members.setdefault(family, []).append(public_id)
    shared = {family: ids for family, ids in members.items() if len(ids) > 1}
    complexity = [c for i in active & sources.keys() if (c := ast_complexity(sources[i])) is not None]
    return {
        "models": len(sources),
        "families": len(members),
        "models_sharing_a_family": sum(map(len, shared.values())),
        "active_models": len(active & sources.keys()),
        "active_families": len({families[i] for i in active if i in families}),
        "active_median_complexity": statistics.median(complexity) if complexity else None,
        "shared_families": [
            {"template_family_id": family, "models": len(ids), "active": sum(i in active for i in ids), "members": ids}
            for family, ids in sorted(shared.items(), key=lambda kv: (-len(kv[1]), kv[0]))
        ],
    }
