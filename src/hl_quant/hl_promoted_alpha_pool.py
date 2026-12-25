"""Dynamic Promoted Neutral Alpha Pool Engine (HyperCore).

Loads Git-versioned, SHA256-verified, AST-validated cross-sectional market-neutral
alpha bundles from ``config/promoted_alphas/``, evaluates each active model in an
isolated pickle-free subprocess against live strictly causal 8-feature HyperCore
bars (``hl_open``, ``hl_high``, ``hl_low``, ``hl_close``, ``hl_notional``,
``hl_trades``, ``hl_rate_h``, ``hl_premium``), tracks per-model live paper
performance with automatic quarantine/tier-upgrade rules, and blends surviving
orthogonal signals into a netted ensemble snapshot.

Security & boundary invariants:
- Zero external monorepo imports or paths.
- Fail-closed path traversal, SHA256 integrity, and AST validation per model.
- Isolated ``python -I`` subprocess with stripped environment (zero secrets) and
  pickle-free JSON/NPZ IPC via :mod:`hl_quant.strategy_sandbox`.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import time
from typing import Any

import numpy as np
import pandas as pd

from hl_quant import alpha_families as af
from hl_quant.portfolio.funding import settle_funding
from hl_quant import strategy_sandbox as ss
from hl_quant.common.io import dict_or_empty
from hl_quant.common.parquet import read_parquet_cached
from hl_quant.common.portfolio_store import portfolio_store
from hl_quant.promoted_evaluation import evaluate_signals

__all__ = [
    "DEFAULT_REGISTRY_DIR",
    "PromotedAlphaEntry",
    "PromotedAlphaPolicy",
    "PromotedAlphaRegistry",
    "PromotedAlphaPoolSnapshot",
    "PromotedPoolGraduationPolicy",
    "build_live_8feat_wide_market",
    "build_promoted_alphas_view",
    "evaluate_promoted_alpha_pool_snapshot",
    "evaluate_promoted_pool_graduation",
    "load_promoted_alpha_registry",
    "load_promoted_pool_graduation_policy",
    "resolve_registry_dir",
]

DEFAULT_REGISTRY_DIR = Path(__file__).resolve().parents[2] / "config" / "promoted_alphas"
MS_PER_HOUR = 3_600_000
_EPS = 1e-12
_PUBLIC_ID_RE = re.compile(r"^[a-z0-9_]{3,40}$")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_VALID_TIERS: frozenset[str] = frozenset({"shadow", "sandbox", "core"})
_VALID_STATUSES: frozenset[str] = frozenset({"active", "retired", "quarantined"})
_MAX_TRACKER_RETURNS = 8760  # 365d hourly history so Bonferroni Core t-stat is not deadlocked at 720h
HOURS_PER_YEAR = 8760.0
# Live evidence floors the daily registry PR cannot loosen. After 48h about half of 24 noise models
# clear a Sharpe of 0.5, and research metrics did not predict live returns (2026-12-16: correlation
# -0.28 OOS / -0.39 T0 over 16 models), so a tier is earned by a t-statistic over a week or more.
EVIDENCE_SANDBOX_MIN_HOURS = 168
EVIDENCE_CORE_MIN_HOURS = 336
# Tracked models before a proof version stored its own number share the pre-v3 specification.
_PROOF_VERSION = 3


def _f(val: object, default: float = 0.0) -> float:
    if isinstance(val, bool):
        return default
    try:
        x = float(val)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return default
    return x if math.isfinite(x) else default


def _fmt_iso_utc(ts_ms: int) -> str:
    return datetime.fromtimestamp(ts_ms / 1000.0, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(path)


def _read_json_dict(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        obj = json.loads(path.read_text(encoding="utf-8"))
        return obj if isinstance(obj, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


@dataclass(frozen=True, slots=True)
class PromotedAlphaPolicy:
    """Governance thresholds for pool sizing, auto-quarantine, and live tier upgrades."""

    max_active_models: int = 25
    max_ensemble_models: int = 48
    max_pair_return_corr: float = 0.45
    max_pair_signal_cosine: float = 0.55
    max_single_model_share: float = 0.25
    quarantine_min_hours_dd: int = 72
    quarantine_max_dd_pct: float = 6.0
    quarantine_min_hours_sharpe: int = 168
    quarantine_min_rolling_sharpe: float = -0.50
    quarantine_max_abs_btc_corr: float = 0.28
    quarantine_max_runtime_errors: int = 3
    live_promote_sandbox_min_hours: int = EVIDENCE_SANDBOX_MIN_HOURS
    live_promote_sandbox_min_sharpe: float = 0.50
    # One-sided t-statistic of the live mean return: Sharpe x sqrt(years observed).
    live_promote_sandbox_min_tstat: float = 1.0
    live_promote_sandbox_max_dd_pct: float = 5.0
    live_promote_sandbox_max_abs_btc_corr: float = 0.20
    live_promote_core_min_hours: int = EVIDENCE_CORE_MIN_HOURS
    live_promote_core_min_sharpe: float = 1.00
    # Core is a claim about one model among max_active_models tried at once: Bonferroni at this
    # family-wise level (about t >= 2.9 for 25 models), never below live_promote_core_min_tstat.
    live_promote_core_min_tstat: float = 2.0
    live_promote_core_family_alpha: float = 0.05
    # Largest capital share of one signal family (direction), so one idea cannot be the whole pool.
    max_direction_share: float = 0.30
    live_promote_core_max_dd_pct: float = 4.0
    live_promote_core_max_abs_btc_corr: float = 0.15
    per_model_timeout_seconds: float = 15.0
    total_eval_budget_seconds: float = 180.0
    tracker_turnover_cost_bps: float = 5.0

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any] | None) -> PromotedAlphaPolicy:
        if not isinstance(raw, Mapping):
            return cls()
        defaults = cls()
        per_model_timeout = max(
            2.0, min(60.0, _f(raw.get("per_model_timeout_seconds"), defaults.per_model_timeout_seconds))
        )
        total_eval_budget = max(
            per_model_timeout,
            min(600.0, _f(raw.get("total_eval_budget_seconds"), defaults.total_eval_budget_seconds)),
        )
        sandbox_min_h = max(
            EVIDENCE_SANDBOX_MIN_HOURS,
            int(_f(raw.get("live_promote_sandbox_min_hours"), defaults.live_promote_sandbox_min_hours)),
        )
        core_min_h = max(
            sandbox_min_h,
            EVIDENCE_CORE_MIN_HOURS,
            int(_f(raw.get("live_promote_core_min_hours"), defaults.live_promote_core_min_hours)),
        )
        return cls(
            max_active_models=max(1, min(100, int(_f(raw.get("max_active_models"), defaults.max_active_models)))),
            max_ensemble_models=max(1, min(100, int(_f(raw.get("max_ensemble_models"), defaults.max_ensemble_models)))),
            max_pair_return_corr=max(0.10, min(1.0, _f(raw.get("max_pair_return_corr"), defaults.max_pair_return_corr))),
            max_pair_signal_cosine=max(0.10, min(1.0, _f(raw.get("max_pair_signal_cosine"), defaults.max_pair_signal_cosine))),
            max_single_model_share=max(
                0.05, min(1.0, _f(raw.get("max_single_model_share"), defaults.max_single_model_share))
            ),
            quarantine_min_hours_dd=max(
                12, int(_f(raw.get("quarantine_min_hours_dd"), defaults.quarantine_min_hours_dd))
            ),
            quarantine_max_dd_pct=max(1.0, _f(raw.get("quarantine_max_dd_pct"), defaults.quarantine_max_dd_pct)),
            quarantine_min_hours_sharpe=max(
                24, int(_f(raw.get("quarantine_min_hours_sharpe"), defaults.quarantine_min_hours_sharpe))
            ),
            quarantine_min_rolling_sharpe=_f(
                raw.get("quarantine_min_rolling_sharpe"), defaults.quarantine_min_rolling_sharpe
            ),
            quarantine_max_abs_btc_corr=max(
                0.10, min(0.95, _f(raw.get("quarantine_max_abs_btc_corr"), defaults.quarantine_max_abs_btc_corr))
            ),
            quarantine_max_runtime_errors=max(
                1, int(_f(raw.get("quarantine_max_runtime_errors"), defaults.quarantine_max_runtime_errors))
            ),
            live_promote_sandbox_min_hours=sandbox_min_h,
            live_promote_sandbox_min_sharpe=_f(
                raw.get("live_promote_sandbox_min_sharpe"), defaults.live_promote_sandbox_min_sharpe
            ),
            live_promote_sandbox_min_tstat=max(
                defaults.live_promote_sandbox_min_tstat,
                _f(raw.get("live_promote_sandbox_min_tstat"), defaults.live_promote_sandbox_min_tstat),
            ),
            live_promote_sandbox_max_dd_pct=max(
                0.5,
                min(25.0, _f(raw.get("live_promote_sandbox_max_dd_pct"), defaults.live_promote_sandbox_max_dd_pct)),
            ),
            live_promote_sandbox_max_abs_btc_corr=max(
                0.05, min(0.50, _f(raw.get("live_promote_sandbox_max_abs_btc_corr"), defaults.live_promote_sandbox_max_abs_btc_corr))
            ),
            live_promote_core_min_hours=core_min_h,
            live_promote_core_min_sharpe=_f(
                raw.get("live_promote_core_min_sharpe"), defaults.live_promote_core_min_sharpe
            ),
            live_promote_core_min_tstat=max(
                defaults.live_promote_core_min_tstat,
                _f(raw.get("live_promote_core_min_tstat"), defaults.live_promote_core_min_tstat),
            ),
            live_promote_core_family_alpha=max(
                1e-4,
                min(
                    defaults.live_promote_core_family_alpha,
                    _f(raw.get("live_promote_core_family_alpha"), defaults.live_promote_core_family_alpha),
                ),
            ),
            max_direction_share=max(
                0.20, min(1.0, _f(raw.get("max_direction_share"), defaults.max_direction_share))
            ),
            live_promote_core_max_dd_pct=max(
                0.5, min(20.0, _f(raw.get("live_promote_core_max_dd_pct"), defaults.live_promote_core_max_dd_pct))
            ),
            live_promote_core_max_abs_btc_corr=max(
                0.05,
                min(
                    0.50,
                    _f(raw.get("live_promote_core_max_abs_btc_corr"), defaults.live_promote_core_max_abs_btc_corr),
                ),
            ),
            per_model_timeout_seconds=per_model_timeout,
            total_eval_budget_seconds=total_eval_budget,
            tracker_turnover_cost_bps=max(
                0.0, min(50.0, _f(raw.get("tracker_turnover_cost_bps"), defaults.tracker_turnover_cost_bps))
            ),
        )


from hl_quant.promoted_pool_policy import (  # noqa: E402  re-exported for backward compatibility
    MODEL_UNIVERSE_FILE,
    PromotedPoolGraduationPolicy as PromotedPoolGraduationPolicy,
    load_promoted_pool_graduation_policy as load_promoted_pool_graduation_policy,
)


@dataclass(frozen=True, slots=True)
class PromotedAlphaEntry:
    """Verified participant-contributed neutral alpha bundle ready for sandboxed execution."""

    public_id: str
    name: str
    direction: str
    venue_mode: str
    tier: str
    status: str
    code_sha256: str
    promoted_at_utc: str
    stage_verified: str
    source: str
    config: dict[str, Any] = field(default_factory=dict)
    metrics: dict[str, Any] = field(default_factory=dict)
    pinned: bool = False


@dataclass(frozen=True, slots=True)
class PromotedAlphaRegistry:
    """Loaded registry metadata, validated entries, and any fail-closed integrity errors."""

    registry_dir: Path
    updated_at_utc: str | None
    last_replenished_date_utc: str | None
    policy: PromotedAlphaPolicy
    models: tuple[PromotedAlphaEntry, ...]
    integrity_errors: tuple[str, ...] = ()


MIN_DISPLAY_SHARPE_HOURS = float(EVIDENCE_SANDBOX_MIN_HOURS)  # avoid 5d noise like -18.70


@dataclass(frozen=True, slots=True)
class PromotedAlphaPoolSnapshot:
    """Latest-bar ensemble weights and full per-model telemetry from the promoted alpha pool."""

    weights: dict[str, float]
    alpha_bps_by_coin: dict[str, float]
    total_models: int
    active_models: int
    quarantined_models: int
    retired_models: int
    tier_counts: dict[str, int]
    internal_netting_pct: float
    bars_used: int
    coins_used: int
    last_replenished_date_utc: str | None
    registry_updated_at_utc: str | None
    model_summaries: list[dict[str, Any]]
    integrity_errors: list[str]
    capital_eligible_models: int = 0
    shadow_isolated_from_capital: bool = False


def resolve_registry_dir(explicit: str | Path | None = None) -> Path:
    """Resolve the promoted alpha registry directory (default repo ``config/promoted_alphas``)."""
    if explicit is not None and str(explicit).strip():
        return Path(explicit).expanduser().resolve()
    env_dir = os.environ.get("HL_PROMOTED_ALPHAS_DIR", "").strip()
    if env_dir:
        return Path(env_dir).expanduser().resolve()
    return DEFAULT_REGISTRY_DIR


def load_promoted_alpha_registry(registry_dir: str | Path | None = None) -> PromotedAlphaRegistry:
    """Load and cryptographically/AST verify all active bundles in ``registry.json``."""
    base = resolve_registry_dir(registry_dir)
    reg_path = base / "registry.json"
    if not reg_path.is_file():
        return PromotedAlphaRegistry(
            registry_dir=base,
            updated_at_utc=None,
            last_replenished_date_utc=None,
            policy=PromotedAlphaPolicy(),
            models=(),
            integrity_errors=(),
        )
    try:
        raw = json.loads(reg_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return PromotedAlphaRegistry(
            registry_dir=base,
            updated_at_utc=None,
            last_replenished_date_utc=None,
            policy=PromotedAlphaPolicy(),
            models=(),
            integrity_errors=(f"registry_parse_error:{type(exc).__name__}",),
        )
    if not isinstance(raw, dict):
        return PromotedAlphaRegistry(
            registry_dir=base,
            updated_at_utc=None,
            last_replenished_date_utc=None,
            policy=PromotedAlphaPolicy(),
            models=(),
            integrity_errors=("registry_not_dict",),
        )

    policy = PromotedAlphaPolicy.from_mapping(raw.get("policy"))
    models_root = (base / "models").resolve()
    entries: list[PromotedAlphaEntry] = []
    errors: list[str] = []
    seen_ids: set[str] = set()

    raw_models = raw.get("models")
    if not isinstance(raw_models, list):
        raw_models = []

    for item in raw_models:
        if not isinstance(item, Mapping):
            errors.append("invalid_model_entry_type")
            continue
        pid = str(item.get("public_id") or "").strip()
        if not _PUBLIC_ID_RE.fullmatch(pid):
            errors.append(f"invalid_public_id:{pid[:32]}")
            continue
        if pid in seen_ids:
            errors.append(f"duplicate_public_id:{pid}")
            continue
        seen_ids.add(pid)

        status = str(item.get("status") or "active").strip().lower()
        if status not in _VALID_STATUSES:
            errors.append(f"{pid}:invalid_status:{status}")
            continue
        tier = str(item.get("tier") or "shadow").strip().lower()
        if tier not in _VALID_TIERS:
            errors.append(f"{pid}:invalid_tier:{tier}")
            continue
        expected_sha = str(item.get("code_sha256") or "").strip().lower()
        if not _SHA256_RE.fullmatch(expected_sha):
            errors.append(f"{pid}:invalid_code_sha256")
            continue

        venue_mode = str(item.get("venue_mode") or "hl_single_venue").strip()
        if venue_mode != "hl_single_venue":
            errors.append(f"{pid}:unsupported_venue_mode:{venue_mode}")
            continue

        model_dir = (models_root / pid).resolve()
        try:
            model_dir.relative_to(models_root)
        except ValueError:
            errors.append(f"{pid}:path_escape")
            continue

        strat_path = (model_dir / "strategy.py").resolve()
        if not strat_path.is_file():
            errors.append(f"{pid}:missing_strategy_file")
            continue
        try:
            source = strat_path.read_text(encoding="utf-8")
        except OSError:
            errors.append(f"{pid}:unreadable_strategy_file")
            continue
        actual_sha = hashlib.sha256(source.encode("utf-8")).hexdigest()
        if actual_sha != expected_sha:
            errors.append(f"{pid}:sha256_mismatch")
            continue

        manifest_path = model_dir / "manifest.json"
        if manifest_path.is_file():
            manifest = _read_json_dict(manifest_path)
            m_sha = str(manifest.get("code_sha256") or "").strip().lower()
            if m_sha and m_sha != expected_sha:
                errors.append(f"{pid}:manifest_sha256_mismatch")
                continue

        try:
            ss.validate_strategy_source(source)
        except ss.StrategySandboxError as exc:
            errors.append(f"{pid}:ast_rejected:{exc}")
            continue

        cfg_path = model_dir / "config.json"
        cfg_obj = _read_json_dict(cfg_path) if cfg_path.is_file() else {}
        if isinstance(item.get("config"), Mapping) and not cfg_obj:
            cfg_obj = dict(item["config"])

        entries.append(
            PromotedAlphaEntry(
                public_id=pid,
                name=str(item.get("name") or pid)[:120],
                direction=str(item.get("direction") or "unknown")[:48],
                venue_mode=venue_mode,
                tier=tier,
                status=status,
                code_sha256=expected_sha,
                promoted_at_utc=str(item.get("promoted_at_utc") or ""),
                stage_verified=str(item.get("stage_verified") or "forward_1d_passed"),
                source=source,
                config=cfg_obj,
                metrics=dict(item.get("metrics") or {}) if isinstance(item.get("metrics"), Mapping) else {},
                pinned=bool(item.get("pinned", False)),
            )
        )

    return PromotedAlphaRegistry(
        registry_dir=base,
        updated_at_utc=str(raw.get("updated_at_utc")) if raw.get("updated_at_utc") else None,
        last_replenished_date_utc=(
            str(raw.get("last_replenished_date_utc")) if raw.get("last_replenished_date_utc") else None
        ),
        policy=policy,
        models=tuple(entries),
        integrity_errors=tuple(errors),
    )


def build_live_8feat_wide_market(
    candles_by_coin: Mapping[str, Sequence[Mapping[str, Any]]],
    funding_by_coin: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    eligible_coins: Sequence[str],
    now_ms: int,
    append_decision_bar: bool = True,
) -> af.WideMarket | None:
    """Build a strictly closed 8-feature HyperCore ``WideMarket`` for live causal strategy evaluation.

    When ``append_decision_bar`` is True (default), appends a single NaN sentinel bar at
    ``last_closed_hour + 1h`` so :class:`hl_quant.strategy_sandbox.WideMarketView`'s ``shift(1)``
    exposes the latest completed candle/funding bar on ``iloc[-1]`` with zero lookahead.
    """
    close_cols: dict[str, pd.Series] = {}
    open_cols: dict[str, pd.Series] = {}
    high_cols: dict[str, pd.Series] = {}
    low_cols: dict[str, pd.Series] = {}
    notional_cols: dict[str, pd.Series] = {}
    trades_cols: dict[str, pd.Series] = {}
    rate_cols: dict[str, pd.Series] = {}
    premium_cols: dict[str, pd.Series] = {}

    for coin in eligible_coins:
        c_rows = candles_by_coin.get(coin) or []
        c_pts: dict[int, tuple[float, float, float, float, float, float]] = {}
        for row in c_rows:
            if not isinstance(row, Mapping):
                continue
            try:
                t_open = int(float(row.get("t", row.get("open_time_ms", 0))))
                t_close = int(float(row.get("T", row.get("close_time_ms", t_open + MS_PER_HOUR - 1))))
                c_px = float(row.get("c", row.get("close", 0.0)))
                o_px = float(row.get("o", row.get("open", c_px)))
                h_px = float(row.get("h", row.get("high", c_px)))
                l_px = float(row.get("l", row.get("low", c_px)))
                v_qty = float(row.get("v", row.get("volume", 0.0)))
                n_tr = float(row.get("n", row.get("trade_count", 0.0)))
            except (TypeError, ValueError):
                continue
            if t_close >= now_ms or not (math.isfinite(c_px) and c_px > 0.0):
                continue
            hr_ms = (t_open // MS_PER_HOUR) * MS_PER_HOUR
            o_val = o_px if (math.isfinite(o_px) and o_px > 0.0) else c_px
            h_val = h_px if (math.isfinite(h_px) and h_px > 0.0) else c_px
            l_val = l_px if (math.isfinite(l_px) and l_px > 0.0) else c_px
            ntl = max(0.0, c_px * v_qty) if math.isfinite(v_qty) else 0.0
            tr = max(0.0, n_tr) if math.isfinite(n_tr) else 0.0
            c_pts[hr_ms] = (o_val, h_val, l_val, c_px, ntl, tr)
        if not c_pts:
            continue

        hrs = sorted(c_pts.keys())
        open_cols[coin] = pd.Series([c_pts[h][0] for h in hrs], index=hrs, dtype=float)
        high_cols[coin] = pd.Series([c_pts[h][1] for h in hrs], index=hrs, dtype=float)
        low_cols[coin] = pd.Series([c_pts[h][2] for h in hrs], index=hrs, dtype=float)
        close_cols[coin] = pd.Series([c_pts[h][3] for h in hrs], index=hrs, dtype=float)
        notional_cols[coin] = pd.Series([c_pts[h][4] for h in hrs], index=hrs, dtype=float)
        trades_cols[coin] = pd.Series([c_pts[h][5] for h in hrs], index=hrs, dtype=float)

        f_rows = funding_by_coin.get(coin) or []
        f_obs: list[tuple[int, int, float, float]] = []
        for row in f_rows:
            if not isinstance(row, Mapping):
                continue
            try:
                t_f = int(float(row.get("time", row.get("time_ms", row.get("t", 0)))))
                fr = float(row.get("fundingRate", row.get("funding_rate", row.get("rate", 0.0))))
                prem = float(row.get("premium", 0.0))
            except (TypeError, ValueError):
                continue
            if t_f > now_ms or not math.isfinite(fr):
                continue
            # Match _collect_hl_coin_frame in run_hl_neutral_sandbox.py: bucket strictly by
            # original floor hour without shifting history when the current-hour settlement arrives.
            hr_ms = (t_f // MS_PER_HOUR) * MS_PER_HOUR
            f_obs.append((t_f, hr_ms, fr, prem if math.isfinite(prem) else 0.0))
        if f_obs:
            f_obs.sort(key=lambda item: item[0])
            f_pts: dict[int, tuple[float, float]] = {}
            for _, hr_ms, fr, prem in f_obs:
                f_pts[hr_ms] = (fr, prem)
            f_hrs = sorted(f_pts.keys())
            rate_cols[coin] = pd.Series([f_pts[h][0] for h in f_hrs], index=f_hrs, dtype=float)
            premium_cols[coin] = pd.Series([f_pts[h][1] for h in f_hrs], index=f_hrs, dtype=float)

    if not close_cols:
        return None

    close_df = pd.DataFrame(close_cols).sort_index()
    coins = sorted(close_df.columns.tolist())
    close_df = close_df.reindex(columns=coins)
    base_hours = close_df.index.to_numpy(dtype=np.int64)
    if len(base_hours) < 2:
        return None

    if append_decision_bar:
        next_hr = int(base_hours[-1]) + MS_PER_HOUR
        hours = np.concatenate([base_hours, np.array([next_hr], dtype=np.int64)])
    else:
        hours = base_hours

    def _align(cols_map: dict[str, pd.Series], *, fill: float | None = None) -> pd.DataFrame:
        df = pd.DataFrame(cols_map).reindex(index=hours, columns=coins).astype(float)
        if fill is not None:
            df = df.fillna(fill)
            if append_decision_bar:
                df.iloc[-1] = np.nan
        return df

    hl_close = _align(close_cols)
    hl_open = _align(open_cols).combine_first(hl_close)
    hl_high = _align(high_cols).combine_first(hl_close)
    hl_low = _align(low_cols).combine_first(hl_close)
    hl_notional = _align(notional_cols, fill=0.0)
    hl_trades = _align(trades_cols, fill=0.0)
    hl_rate_h = _align(rate_cols, fill=0.0)
    hl_premium = _align(premium_cols, fill=0.0)

    ff_close = hl_close.ffill()
    hl_ret_next = (ff_close / ff_close.shift(1) - 1.0).where(hl_close.notna(), 0.0).fillna(0.0)
    hl_fund_next = hl_rate_h.shift(-1).fillna(0.0)
    empty_nan = pd.DataFrame(np.nan, index=hours, columns=coins, dtype=float)
    empty_zero = pd.DataFrame(0.0, index=hours, columns=coins, dtype=float)

    return af.WideMarket(
        hours=hours,
        coins=coins,
        hl_close=hl_close,
        hl_ret_next=hl_ret_next,
        hl_fund_next=hl_fund_next,
        hl_rate_h=hl_rate_h,
        hl_notional=hl_notional,
        bybit_close=empty_nan.copy(),
        bybit_ret_next=empty_zero.copy(),
        bybit_fund_next=empty_zero.copy(),
        bybit_rate_h=empty_nan.copy(),
        bybit_notional=empty_nan.copy(),
        binance_close=empty_nan.copy(),
        binance_ret_next=empty_zero.copy(),
        binance_fund_next=empty_zero.copy(),
        binance_rate_h=empty_nan.copy(),
        binance_notional=empty_nan.copy(),
        okx_close=empty_nan.copy(),
        okx_ret_next=empty_zero.copy(),
        okx_fund_next=empty_zero.copy(),
        okx_rate_h=empty_nan.copy(),
        okx_notional=empty_nan.copy(),
        hl_open=hl_open,
        hl_high=hl_high,
        hl_low=hl_low,
        hl_trades=hl_trades,
        hl_premium=hl_premium,
    )


def _risk_scale(r: np.ndarray) -> float:
    """Newey-West with a sample variance floor so negative autocorrelation never boosts admission."""
    centered = r - r.mean()
    variance = float(np.var(r, ddof=1))
    lags = min(len(r) - 1, max(1, int(4 * (len(r) / 100) ** (2 / 9))))
    extra = sum(
        2 * (1 - k / (lags + 1)) * float(centered[k:] @ centered[:-k]) / len(r)
        for k in range(1, lags + 1)
    )
    return math.sqrt(variance + max(0.0, extra))


def _rolling_sharpe_and_btc_corr(
    ret_hist: Sequence[float],
    btc_hist: Sequence[float],
    step_hours_hist: Sequence[float],
) -> tuple[float | None, float | None]:
    n = min(len(ret_hist), len(btc_hist), len(step_hours_hist))
    if n < 24:
        return None, None
    r = np.asarray(ret_hist[-n:], dtype=float)
    b = np.asarray(btc_hist[-n:], dtype=float)
    dt = np.asarray(step_hours_hist[-n:], dtype=float)
    valid = np.isfinite(r) & np.isfinite(b) & np.isfinite(dt) & (dt > 0.0)
    r, b, dt = r[valid], b[valid], dt[valid]
    if len(r) < 24:
        return None, None
    mean_dt = max(0.5, float(np.median(dt)))
    periods_per_year = 8760.0 / mean_dt
    sd = _risk_scale(r)
    sharpe: float | None = None
    if sd > _EPS and math.isfinite(sd):
        sr = (float(np.mean(r)) / sd) * math.sqrt(periods_per_year)
        if math.isfinite(sr):
            sharpe = round(sr, 4)

    btc_corr: float | None = None
    b_sd = float(np.std(b, ddof=1))
    if sd > _EPS and b_sd > _EPS:
        corr = float(np.corrcoef(r, b)[0, 1])
        if math.isfinite(corr):
            btc_corr = round(corr, 4)
    return sharpe, btc_corr


def _extract_latest_coin_mark(
    coin: str,
    candles_by_coin: Mapping[str, Sequence[Mapping[str, Any]]],
    funding_by_coin: Mapping[str, Sequence[Mapping[str, Any]]],
    live_ctxs: Mapping[str, Mapping[str, Any]] | None,
    *,
    now_ms: int,
) -> tuple[float, float | None]:
    """Extract latest closed-bar price and funding rate for a coin outside the eligible universe."""
    best_c_hr = -1
    best_px = 0.0
    for row in candles_by_coin.get(coin) or ():
        if not isinstance(row, Mapping):
            continue
        try:
            t_open = int(float(row.get("t", row.get("open_time_ms", 0))))
            t_close = int(float(row.get("T", row.get("close_time_ms", t_open + MS_PER_HOUR - 1))))
            c_px = float(row.get("c", row.get("close", 0.0)))
        except (TypeError, ValueError):
            continue
        if t_close >= now_ms or not (math.isfinite(c_px) and c_px > 0.0):
            continue
        hr_ms = (t_open // MS_PER_HOUR) * MS_PER_HOUR
        if hr_ms >= best_c_hr:
            best_c_hr = hr_ms
            best_px = c_px

    if best_px <= 0.0 and isinstance(live_ctxs, Mapping):
        ctx = live_ctxs.get(coin)
        if isinstance(ctx, Mapping):
            for key in ("mark_px", "mid_px", "oracle_px"):
                px = _f(ctx.get(key), 0.0)
                if px > 0.0:
                    best_px = px
                    break

    best_f_ts = -1
    best_rate: float | None = None
    for row in funding_by_coin.get(coin) or ():
        if not isinstance(row, Mapping):
            continue
        try:
            t_f = int(float(row.get("time", row.get("time_ms", row.get("t", 0)))))
            fr = float(row.get("fundingRate", row.get("funding_rate", row.get("rate", 0.0))))
        except (TypeError, ValueError):
            continue
        if t_f > now_ms or not math.isfinite(fr):
            continue
        if t_f >= best_f_ts:
            best_f_ts = t_f
            best_rate = fr

    if best_rate is None and isinstance(live_ctxs, Mapping):
        ctx = live_ctxs.get(coin)
        if isinstance(ctx, Mapping):
            for key in ("funding_hourly", "funding_rate_h", "funding_rate", "funding"):
                raw_fr = ctx.get(key)
                if raw_fr is not None and not isinstance(raw_fr, bool):
                    try:
                        fr_val = float(raw_fr)
                    except (TypeError, ValueError):
                        fr_val = math.nan
                    if math.isfinite(fr_val):
                        best_rate = fr_val
                        break

    return best_px, best_rate


def _is_runtime_quarantined_record(
    rec: Mapping[str, Any],
    *,
    entry: PromotedAlphaEntry,
    policy: PromotedAlphaPolicy,
) -> bool:
    """Return True when a tracked active model already tripped runtime-error quarantine on the same code SHA."""
    prev_sha = str(rec.get("code_sha256") or "").strip().lower()
    if (prev_sha and prev_sha != entry.code_sha256) or (rec.get("proof_hash") and not _same_proof(rec, entry, policy)):
        return False
    consec_errs = int(_f(rec.get("consecutive_runtime_errors"), 0.0))
    return consec_errs >= policy.quarantine_max_runtime_errors


def _proof_hash(entry: PromotedAlphaEntry, policy: PromotedAlphaPolicy) -> str:
    """Live evidence belongs to an economic specification, not a public ID.

    Only what changes the tracked return counts: the model's code, config, venue and direction and
    the tracker's turnover cost. Admission thresholds, quarantine limits and evaluation budgets judge
    the evidence; hashing them (valuation 2) restarted every model's live record whenever a daily
    registry PR or a policy change touched any of them.
    """
    spec = {
        "valuation": _PROOF_VERSION, "code": entry.code_sha256, "config": entry.config,
        "venue": entry.venue_mode, "direction": entry.direction,
        "turnover_cost_bps": policy.tracker_turnover_cost_bps,
    }
    return hashlib.sha256(json.dumps(spec, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _same_proof(rec: Mapping[str, Any], entry: PromotedAlphaEntry, policy: PromotedAlphaPolicy) -> bool:
    """True when the record's live evidence belongs to this specification.

    A pre-v3 record hashed the whole policy, so its hash cannot be recomputed. It carries on when the
    code is unchanged: valuation 2 already fixed the tracked return model, and v3 keeps its fields.
    """
    if rec.get("code_sha256") != entry.code_sha256:
        return False
    if int(_f(rec.get("proof_version"), 0.0)) >= _PROOF_VERSION:
        return rec.get("proof_hash") == _proof_hash(entry, policy)
    return bool(rec.get("proof_hash")) and rec.get("direction", entry.direction) == entry.direction


def live_tstat(sharpe: float | None, live_hours: float) -> float | None:
    """One-sided t-statistic of the mean return: annualized Sharpe x sqrt(years observed)."""
    if sharpe is None or not math.isfinite(float(sharpe)) or live_hours <= 0.0:
        return None
    return round(float(sharpe) * math.sqrt(live_hours / HOURS_PER_YEAR), 4)


def core_tstat_threshold(policy: PromotedAlphaPolicy) -> float:
    """Bonferroni one-sided threshold over max_active_models simultaneous trials (floor: core_min_tstat)."""
    from statistics import NormalDist

    trials = max(1, min(int(policy.max_active_models), int(policy.max_ensemble_models)))
    z = NormalDist().inv_cdf(1.0 - float(policy.live_promote_core_family_alpha) / trials)
    return round(max(float(policy.live_promote_core_min_tstat), z), 4)


def _update_model_tracker_entry(
    rec: dict[str, Any],
    *,
    entry: PromotedAlphaEntry,
    new_weights: dict[str, float],
    latest_prices: Mapping[str, float],
    latest_rates: Mapping[str, float],
    funding_by_coin: Mapping[str, Sequence[Mapping[str, Any]]] | None = None,
    now_ms: int,
    policy: PromotedAlphaPolicy,
    runtime_error: str | None,
    preserve_consec_errors: bool = False,
) -> dict[str, Any]:
    """Advance one model's persistent live paper tracking record and evaluate quarantine/promotion."""
    proof_hash = _proof_hash(entry, policy)
    changed = not _same_proof(rec, entry, policy)
    pending = {} if changed else dict(rec.get("pending_funding") or {})
    if changed:
        # New strategy source under the same public_id must earn its own live proof from scratch.
        prev_ms = 0
        prev_weights: dict[str, Any] = {}
        prev_prices: dict[str, Any] = {}
        equity = 1.0
        hwm = 1.0
        live_hours = 0.0
        max_dd_pct = 0.0
        ret_hist: list[float] = []
        btc_hist: list[float] = []
        dt_hist: list[float] = []
        consec_errs = int(_f(rec.get("consecutive_runtime_errors"), 0)) if preserve_consec_errors else 0
    else:
        prev_ms = int(_f(rec.get("last_tick_ms"), 0.0))
        prev_weights = dict_or_empty(rec.get("last_weights"))
        prev_prices = dict_or_empty(rec.get("last_prices"))
        equity = _f(rec.get("equity"), 1.0)
        hwm = max(equity, _f(rec.get("hwm"), 1.0))
        live_hours = max(0.0, _f(rec.get("live_hours"), 0.0))
        max_dd_pct = min(0.0, _f(rec.get("live_max_dd_pct"), 0.0))
        ret_hist = [float(x) for x in (rec.get("ret_hist") or []) if isinstance(x, (int, float)) and math.isfinite(x)]
        btc_hist = [float(x) for x in (rec.get("btc_hist") or []) if isinstance(x, (int, float)) and math.isfinite(x)]
        dt_hist = [float(x) for x in (rec.get("dt_hist") or []) if isinstance(x, (int, float)) and math.isfinite(x)]
        consec_errs = int(_f(rec.get("consecutive_runtime_errors"), 0.0))

    if prev_ms and now_ms <= prev_ms and not runtime_error and not preserve_consec_errors:
        return rec
    if runtime_error:
        consec_errs += 1
    elif not preserve_consec_errors:
        consec_errs = 0

    elapsed_h = 0.0
    if prev_ms > 0 and now_ms > prev_ms:
        elapsed_h = min(24.0, (now_ms - prev_ms) / float(MS_PER_HOUR))

    all_coins = set(prev_weights.keys()) | set(new_weights.keys())
    turnover = sum(abs(_f(new_weights.get(c), 0.0) - _f(prev_weights.get(c), 0.0)) for c in all_coins)
    cost_pnl = -(turnover * (policy.tracker_turnover_cost_bps / 10_000.0))

    has_holding_period = elapsed_h > 0 and bool(prev_weights) and bool(prev_prices)
    is_post_quarantine_idle = (
        not prev_weights
        and not new_weights
        and (entry.status == "quarantined" or preserve_consec_errors)
    )

    if equity <= 0:
        new_weights = {}
    elif elapsed_h > 0 and latest_prices and (not is_post_quarantine_idle or pending):
        price_pnl = 0.0
        fund_pnl = 0.0
        if has_holding_period:
            for coin, w_raw in prev_weights.items():
                w = _f(w_raw, 0.0)
                if abs(w) <= _EPS:
                    continue
                p0 = _f(prev_prices.get(coin), 0.0)
                p1 = _f(latest_prices.get(coin), 0.0)
                if p0 > 0.0 and p1 > 0.0:
                    price_pnl += w * (p1 / p0 - 1.0)

        for coin in sorted(set(prev_weights) | set(pending)):
            paid, late, missing = settle_funding(
                (funding_by_coin or {}).get(coin) or (), pending=pending.get(coin, []),
                start_ms=prev_ms, end_ms=now_ms, cap_hours=24.0,
                notional=equity * _f(prev_weights.get(coin), 0.0),
                indicative_rate=_f(latest_rates.get(coin), 0.0), opened_ms=0,
            )
            fund_pnl += (paid + late) / equity
            if missing:
                pending[coin] = missing
            else:
                pending.pop(coin, None)
        net_ret = price_pnl + fund_pnl + cost_pnl

        btc_p0 = _f(prev_prices.get("BTC"), 0.0)
        btc_p1 = _f(latest_prices.get("BTC"), 0.0)
        btc_ret = (btc_p1 / btc_p0 - 1.0) if (btc_p0 > 0.0 and btc_p1 > 0.0) else 0.0

        equity *= 1.0 + net_ret
        hwm = max(hwm, equity)
        cur_dd_pct = (equity / hwm - 1.0) * 100.0
        max_dd_pct = min(max_dd_pct, cur_dd_pct)
        # Keep actual returns (including exit costs) in the risk series. Failed evaluations
        # and missing benchmark marks must not earn time toward a promotion.
        if not runtime_error and not pending and elapsed_h >= 0.45 and btc_p0 > 0.0 and btc_p1 > 0.0:
            live_hours += min(elapsed_h, 2.0)
        ret_hist = (ret_hist + [round(net_ret, 8)])[-_MAX_TRACKER_RETURNS:]
        btc_hist = (btc_hist + [round(btc_ret, 8)])[-_MAX_TRACKER_RETURNS:]
        dt_hist = (dt_hist + [round(elapsed_h, 4)])[-_MAX_TRACKER_RETURNS:]
    elif not prev_weights and turnover > _EPS:
        # Initial entry from flat (or intra-hour entry): charge entry turnover cost immediately
        # without distorting live_hours or adding a zero-duration observation to ret_hist.
        equity *= 1.0 + cost_pnl
        hwm = max(hwm, equity)
        cur_dd_pct = (equity / hwm - 1.0) * 100.0
        max_dd_pct = min(max_dd_pct, cur_dd_pct)

    live_sharpe, live_btc_corr = _rolling_sharpe_and_btc_corr(ret_hist, btc_hist, dt_hist)
    live_total_return_pct = (equity - 1.0) * 100.0

    # Evaluate automatic quarantine & live tier promotion
    quarantine_reason: str | None = None
    if equity <= 0:
        quarantine_reason = "insolvent"
    elif entry.status == "quarantined":
        quarantine_reason = "registry_quarantined"
    elif consec_errs >= policy.quarantine_max_runtime_errors:
        quarantine_reason = f"runtime_errors:{consec_errs}"
    elif live_hours >= policy.quarantine_min_hours_dd and max_dd_pct <= -policy.quarantine_max_dd_pct:
        quarantine_reason = f"live_dd_breach:{max_dd_pct:.2f}%<=-{policy.quarantine_max_dd_pct:.2f}%"
    elif (
        live_hours >= policy.quarantine_min_hours_sharpe
        and live_sharpe is not None
        and live_sharpe < policy.quarantine_min_rolling_sharpe
    ):
        quarantine_reason = f"live_sharpe_decay:{live_sharpe:.2f}<{policy.quarantine_min_rolling_sharpe:.2f}"
    elif (
        live_hours >= policy.quarantine_min_hours_dd
        and live_btc_corr is not None
        and abs(live_btc_corr) > policy.quarantine_max_abs_btc_corr
    ):
        quarantine_reason = f"live_btc_corr_drift:{live_btc_corr:.3f}"

    # Live effective_tier is governed strictly by live production tracker proof (48h+ -> sandbox,
    # 168h+ -> core) and automatically demotes back to shadow on live degradation, preventing an
    # offline registry_tier from bypassing live capital gates.
    effective_tier = "shadow"
    # Hours without a position prove nothing: only the hours with a return count toward admission.
    active_steps = [min(d, 2.0) for r, d in zip(ret_hist, dt_hist, strict=False) if r != 0.0 and d > 0.0]
    obs_count = len(active_steps)
    min_sandbox_obs = max(24, int(policy.live_promote_sandbox_min_hours * 0.75))
    min_core_obs = max(min_sandbox_obs, int(policy.live_promote_core_min_hours * 0.75))
    clean_live_hours = sum(min(d, 2.0) for d in dt_hist if d > 0.0)
    proof_hours = min(live_hours, clean_live_hours) if dt_hist else 0.0
    eff_live_hours = min(proof_hours, sum(active_steps))
    btc_corr_finite = live_btc_corr is not None and math.isfinite(live_btc_corr)
    sharpe_finite = live_sharpe is not None and math.isfinite(live_sharpe)
    tstat = live_tstat(live_sharpe, proof_hours)  # the Sharpe covers the idle hours too

    if quarantine_reason is None and not runtime_error and not pending:
        core_ok = (
            eff_live_hours >= policy.live_promote_core_min_hours
            and obs_count >= min_core_obs
            and live_total_return_pct > 0.0
            and sharpe_finite
            and float(live_sharpe or 0.0) >= policy.live_promote_core_min_sharpe
            and tstat is not None
            and tstat >= core_tstat_threshold(policy)
            and max_dd_pct > -policy.live_promote_core_max_dd_pct
            and btc_corr_finite
            and abs(float(live_btc_corr or 0.0)) <= policy.live_promote_core_max_abs_btc_corr
        )
        sandbox_ok = (
            eff_live_hours >= policy.live_promote_sandbox_min_hours
            and obs_count >= min_sandbox_obs
            and live_total_return_pct > 0.0
            and sharpe_finite
            and float(live_sharpe or 0.0) >= policy.live_promote_sandbox_min_sharpe
            and tstat is not None
            and tstat >= policy.live_promote_sandbox_min_tstat
            and max_dd_pct > -policy.live_promote_sandbox_max_dd_pct
            and btc_corr_finite
            and abs(float(live_btc_corr or 0.0)) <= policy.live_promote_sandbox_max_abs_btc_corr
        )
        if core_ok:
            effective_tier = "core"
        elif sandbox_ok:
            effective_tier = "sandbox"

    return {
        "public_id": entry.public_id,
        "name": entry.name,
        "direction": entry.direction,
        "code_sha256": entry.code_sha256,
        "proof_hash": proof_hash,
        "proof_version": _PROOF_VERSION,
        "pending_funding": pending,
        "funding_unconfirmed_count": sum(map(len, pending.values())),
        "funding_estimate_pending": sum(item["estimate"] for rows in pending.values() for item in rows),
        "registry_tier": entry.tier,
        "effective_tier": effective_tier,
        "status": "quarantined" if quarantine_reason else entry.status,
        "quarantined": bool(quarantine_reason),
        "quarantine_reason": quarantine_reason,
        "last_runtime_error": (
            runtime_error[:200]
            if runtime_error
            else (rec.get("last_runtime_error") if preserve_consec_errors else None)
        ),
        "consecutive_runtime_errors": consec_errs,
        "equity": round(equity, 8),
        "hwm": round(hwm, 8),
        "live_hours": round(live_hours, 2),
        "live_total_return_pct": round(live_total_return_pct, 4),
        "live_max_dd_pct": round(max_dd_pct, 4),
        "live_sharpe": live_sharpe,
        "live_tstat": tstat,
        "live_effective_hours": round(eff_live_hours, 2),
        "obs_count": obs_count,
        "live_btc_corr": live_btc_corr,
        "last_tick_ms": int(now_ms),
        "last_weights": {c: round(float(v), 6) for c, v in new_weights.items() if abs(float(v)) > 1e-6},
        "last_prices": {c: round(float(p), 8) for c, p in latest_prices.items() if p > 0.0},
        "ret_hist": ret_hist,
        "btc_hist": btc_hist,
        "dt_hist": dt_hist,
    }


from hl_quant.portfolio.promoted_pool_allocation import (  # noqa: E402
    apply_display_sharpe_floor as _sharpe_floor, cap_and_normalize_shares as _cap_and_normalize_shares,  # noqa: F401
    cap_direction_shares as _cap_direction_shares, model_count_fields as _model_count_fields,  # noqa: F401
    partition_model_counts as _partition_model_counts, select_ensemble,  # noqa: F401
)
def _apply_display_sharpe_floor(models: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return _sharpe_floor(models, min_hours=MIN_DISPLAY_SHARPE_HOURS)


def _persist_tracker(tracker_path: Path | None, tracker_models: Mapping[str, Any], *, now_ms: int) -> None:
    if tracker_path is None:
        return
    _atomic_write_json(
        tracker_path,
        {
            "schema": "hl_promoted_alpha_tracker_v1",
            "updated_at_utc": _fmt_iso_utc(now_ms),
            "models": tracker_models,
        },
    )


def _first_day_return_pct(entry: PromotedAlphaEntry) -> float | None:
    """Research stores a fractional return. A passed drawdown guard can still have negative P&L."""
    value = _opt_finite_float(entry.metrics.get("fwd_1d_return"))
    return _opt_finite_float(value * 100.0) if value is not None else None


def _daily_model_universe(state_dir: Path | None, eligible_coins: Sequence[str], now_ms: int) -> list[str]:
    """Coins the models see today: every coin that passed the book's filters since the previous UTC midnight.

    Those filters (24h volume near the floor, spread, stop cooldown) change the set on more than half of the
    hourly ticks, and each change re-ranks every model and opens or closes its fixed pairs. They limit what
    the book trades, not what the models look at: the caller drops the coins that do not pass now.
    """
    if state_dir is None:
        return list(eligible_coins)
    path = state_dir / MODEL_UNIVERSE_FILE
    doc = _read_json_dict(path)
    day_ms = 24 * MS_PER_HOUR
    today = now_ms // day_ms
    passed = {c: int(_f(ts)) for c, ts in dict_or_empty(doc.get("last_passed_ms")).items()}
    passed.update(dict.fromkeys(eligible_coins, now_ms))
    passed = {c: ts for c, ts in passed.items() if ts >= (today - 1) * day_ms}
    coins = doc.get("coins") if doc.get("day") == today else None
    if not coins:
        coins = sorted(passed)
    _atomic_write_json(path, {"day": today, "coins": coins, "last_passed_ms": passed})
    return [str(c) for c in coins]


def _build_model_summary(
    entry: PromotedAlphaEntry,
    rec: Mapping[str, Any],
    *,
    active_signal: bool,
    budget_deferred: bool = False,
) -> dict[str, Any]:
    eff_tier = str(rec.get("effective_tier") or "shadow")
    is_quar = bool(rec.get("quarantined"))
    summary: dict[str, Any] = {
        "public_id": entry.public_id,
        "name": entry.name,
        "direction": entry.direction,
        "pinned": bool(entry.pinned),
        "registry_tier": entry.tier,
        "effective_tier": eff_tier,
        "stage_verified": entry.stage_verified,
        "forward_1d_return_pct": _first_day_return_pct(entry),
        "promoted_at_utc": entry.promoted_at_utc,
        "code_sha256": entry.code_sha256[:12],
        "proof_hash": rec.get("proof_hash"),
        "funding_unconfirmed_count": rec.get("funding_unconfirmed_count", 0),
        "status": str(rec.get("status") or ("quarantined" if is_quar else entry.status)),
        "quarantined": is_quar,
        "quarantine_reason": rec.get("quarantine_reason"),
        "runtime_failed": bool(rec.get("last_runtime_error")),
        "active_signal": bool(active_signal and not is_quar),
        "ensemble_share": 0.0,
        "live_hours": _f(rec.get("live_hours"), 0.0),
        "live_effective_hours": rec.get("live_effective_hours"),
        "obs_count": rec.get("obs_count"),
        "live_total_return_pct": _f(rec.get("live_total_return_pct"), 0.0),
        "live_max_dd_pct": _f(rec.get("live_max_dd_pct"), 0.0),
        "live_sharpe": rec.get("live_sharpe"),
        "live_tstat": rec.get("live_tstat"),
        "live_btc_corr": rec.get("live_btc_corr"),
        "t0_stressed_sharpe": entry.metrics.get("t0_stressed_sharpe"),
        "t0_lag1h_sharpe": entry.metrics.get("t0_lag1h_sharpe"),
        "oou_stressed_sharpe": entry.metrics.get("oou_stressed_sharpe"),
        "novelty_deg": entry.metrics.get("novelty_deg"),
    }
    if budget_deferred:
        summary["budget_deferred"] = True
    return summary


def evaluate_promoted_alpha_pool_snapshot(
    candles_by_coin: Mapping[str, Sequence[Mapping[str, Any]]],
    funding_by_coin: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    eligible_coins: Sequence[str],
    now_ms: int,
    registry_dir: str | Path | None = None,
    state_dir: Path | None = None,
    min_assets: int = 8,
    live_ctxs: Mapping[str, Mapping[str, Any]] | None = None,
    eval_budget_seconds: float | None = None,
    graduation_policy: PromotedPoolGraduationPolicy | None = None,
) -> PromotedAlphaPoolSnapshot:
    """Evaluate all verified models in the promoted alpha registry on live HyperCore bars."""
    registry = load_promoted_alpha_registry(registry_dir)
    grad_pol = graduation_policy if graduation_policy is not None else load_promoted_pool_graduation_policy()
    market = build_live_8feat_wide_market(
        candles_by_coin,
        funding_by_coin,
        eligible_coins=_daily_model_universe(state_dir, eligible_coins, now_ms),
        now_ms=now_ms,
        append_decision_bar=True,
    )
    bars_used = int(len(market.hours) - 1) if market is not None else 0
    coins_used = int(len(market.coins)) if market is not None else 0

    tracker_path = (state_dir / "model_tracker.json") if state_dir is not None else None
    summary_path = (state_dir / "pool_summary.json") if state_dir is not None else None
    tracker_doc = _read_json_dict(tracker_path) if tracker_path is not None else {}
    tracker_models: dict[str, dict[str, Any]] = (
        dict(tracker_doc.get("models") or {}) if isinstance(tracker_doc.get("models"), dict) else {}
    )

    if state_dir is not None:
        for entry in registry.models:
            old = tracker_models.get(entry.public_id)
            if old and not _same_proof(old, entry, registry.policy):
                digest = hashlib.sha256(json.dumps(old, sort_keys=True).encode()).hexdigest()
                archive = state_dir / "tracker_archive" / f"{digest}.json"
                if not archive.exists():
                    archive.parent.mkdir(exist_ok=True)
                    _atomic_write_json(archive, {"public_id": entry.public_id, "record": old})

    eligible_prices: dict[str, float] = {}
    latest_prices: dict[str, float] = {}
    latest_rates: dict[str, float] = {}
    if market is not None and len(market.hours) >= 2:
        last_close = market.hl_close.iloc[-2]
        last_rate = market.hl_rate_h.iloc[-2]
        for c in market.coins:
            c_str = str(c)
            px = _f(last_close.get(c), 0.0)
            if px > 0.0:
                eligible_prices[c_str] = px
                latest_prices[c_str] = px
            latest_rates[c_str] = _f(last_rate.get(c), 0.0)

    # Mark previously held coins (and BTC benchmark) even when dropped from eligible_coins
    # so exits capture their full price/funding return before weights are restricted to eligible_coins.
    tracked_coins: set[str] = {"BTC"}
    for rec in tracker_models.values():
        if isinstance(rec, Mapping):
            lw = rec.get("last_weights")
            if isinstance(lw, Mapping):
                for coin in lw:
                    tracked_coins.add(str(coin))
    for coin in sorted(tracked_coins):
        if coin not in latest_prices or coin not in latest_rates:
            mark_px, mark_rate = _extract_latest_coin_mark(
                coin,
                candles_by_coin,
                funding_by_coin,
                live_ctxs,
                now_ms=now_ms,
            )
            if coin not in latest_prices and mark_px > 0.0:
                latest_prices[coin] = mark_px
            if coin not in latest_rates and mark_rate is not None:
                latest_rates[coin] = mark_rate

    tier_counts: dict[str, int] = {"shadow": 0, "sandbox": 0, "core": 0}
    quarantined_count = 0
    unit_weights_by_model: dict[str, dict[str, float]] = {}
    effective_tier_by_model: dict[str, str] = {}
    raw_model_scores: dict[str, float] = {}
    model_summaries: list[dict[str, Any]] = []

    retired_entries = [m for m in registry.models if m.status == "retired"]
    retired_count = len(retired_entries)
    registry_quarantined_entries = [m for m in registry.models if m.status == "quarantined"]
    active_candidates = [m for m in registry.models if m.status == "active"]

    runtime_quarantined_entries: list[PromotedAlphaEntry] = []
    runnable_active_entries: list[PromotedAlphaEntry] = []
    for entry in active_candidates:
        prev_rec = tracker_models.get(entry.public_id)
        if isinstance(prev_rec, Mapping) and _is_runtime_quarantined_record(
            prev_rec, entry=entry, policy=registry.policy
        ):
            runtime_quarantined_entries.append(entry)
        else:
            runnable_active_entries.append(entry)

    runnable_active_entries.sort(key=lambda entry: not entry.pinned)  # pinned curated entries take priority slots
    # Apply max_active_models strictly to runnable active entries so quarantined entries never starve healthy ones.
    # Retain a hash-bearing row for every waiting model without spending a slot or fabricating proof.
    for entry in runnable_active_entries[registry.policy.max_active_models:]:
        row = _build_model_summary(entry, {"proof_hash": _proof_hash(entry, registry.policy)}, active_signal=False)
        row["capacity_excluded"] = True
        model_summaries.append(row)
    runnable_active_entries = runnable_active_entries[: registry.policy.max_active_models]

    # Report and settle quarantined entries without launching subprocesses or consuming active slots.
    for entry in (*registry_quarantined_entries, *runtime_quarantined_entries):
        prev_rec = tracker_models.get(entry.public_id)
        if not isinstance(prev_rec, dict):
            prev_rec = {}
        updated_rec = _update_model_tracker_entry(
            prev_rec,
            entry=entry,
            new_weights={},
            latest_prices=latest_prices,
            latest_rates=latest_rates,
            funding_by_coin=funding_by_coin,
            now_ms=now_ms,
            policy=registry.policy,
            runtime_error=None,
            preserve_consec_errors=True,
        )
        tracker_models[entry.public_id] = updated_rec
        quarantined_count += 1
        model_summaries.append(_build_model_summary(entry, updated_rec, active_signal=False))

    eval_started = time.monotonic()
    eff_budget = (
        max(1.0, float(eval_budget_seconds))
        if eval_budget_seconds is not None
        else float(registry.policy.total_eval_budget_seconds)
    )
    # A replay of yesterday's bars must never earn a new hour of live track record.
    current_market = market if market is not None and market.hours[-1] == now_ms // MS_PER_HOUR * MS_PER_HOUR else None
    signals = list(evaluate_signals(
        runnable_active_entries, current_market, eligible_prices, min_assets=min_assets,
        timeout=registry.policy.per_model_timeout_seconds, budget=eff_budget,
    ))
    failed = sum(1 for signal in signals if signal.error)
    if failed > max(3, sum(1 for signal in signals if not signal.deferred) // 2):
        # Most models failing at once is a broken sandbox, not broken models: three such ticks would
        # quarantine all of them until their code changes. Their records wait for the next tick instead.
        signals = [replace(s, error=None, deferred="sandbox") if s.error else s for s in signals]
    for entry, signal in zip(runnable_active_entries, signals, strict=True):
        prev_rec = tracker_models.get(entry.public_id)
        if not isinstance(prev_rec, dict) or not _same_proof(prev_rec, entry, registry.policy):
            prev_rec = {}

        missing_marks = any(
            latest_prices.get(c, 0.0) <= 0.0 for c in (prev_rec.get("last_weights") or {})
        )
        if signal.deferred or missing_marks:
            # Avoid recording a fake exit, zero return or successful execution on incomplete data.
            row = _build_model_summary(
                entry, prev_rec, active_signal=False, budget_deferred=signal.deferred == "budget"
            )
            row["deferred_reason"] = signal.deferred or "marks"
            if row["quarantined"]:
                quarantined_count += 1
            else:
                key = row["effective_tier"]
                tier_counts[key] = tier_counts.get(key, 0) + 1
            model_summaries.append(row)
            continue

        model_weights, runtime_error = signal.weights, signal.error
        updated_rec = _update_model_tracker_entry(
            prev_rec,
            entry=entry,
            new_weights=model_weights,
            latest_prices=latest_prices,
            latest_rates=latest_rates,
            funding_by_coin=funding_by_coin,
            now_ms=now_ms,
            policy=registry.policy,
            runtime_error=runtime_error,
        )
        tracker_models[entry.public_id] = updated_rec
        if runtime_error is not None:
            # Checkpoint runtime failures immediately so quarantine accumulation survives hard aborts.
            _persist_tracker(tracker_path, tracker_models, now_ms=now_ms)

        eff_tier = str(updated_rec["effective_tier"])
        is_quar = bool(updated_rec["quarantined"])
        if is_quar:
            quarantined_count += 1
        else:
            tier_counts[eff_tier] = tier_counts.get(eff_tier, 0) + 1
            if model_weights:
                # The tracker follows the model at its own size; the ensemble gives each model an equal share.
                model_gross = sum(abs(w) for w in model_weights.values())
                unit_weights_by_model[entry.public_id] = {c: w / model_gross for c, w in model_weights.items()}
                effective_tier_by_model[entry.public_id] = eff_tier
                # Equal weight across eligible live models: in-sample T0 Sharpe and tier did not
                # predict forward results, and tilting toward leaders lost in replays.
                raw_model_scores[entry.public_id] = 1.0

        model_summaries.append(_build_model_summary(entry, updated_rec, active_signal=bool(model_weights)))

    # Capital-isolation invariant: once >= sandbox_min_models graduated (sandbox/core) models are live
    # (the threshold that unlocks Autopilot Sandbox/Core capital), newly added shadow models continue
    # to be evaluated and tracked in model_tracker.json but receive 0% ensemble share until they earn
    # their own 48h+ live production proof. While < sandbox_min_models graduated models exist, the
    # Autopilot cap is strictly 0% NAV and all active models participate in the paper proving ground.
    graduated_signal_ids = [
        pid for pid in raw_model_scores if effective_tier_by_model.get(pid) in ("sandbox", "core")
    ]
    shadow_isolated = len(graduated_signal_ids) >= grad_pol.sandbox_min_models
    capital_pool_ids = graduated_signal_ids if shadow_isolated else list(raw_model_scores)
    shares, pruning_summary = select_ensemble(
        {pid: unit_weights_by_model[pid] for pid in capital_pool_ids}, tracker_models, registry.policy,
        directions={e.public_id: e.direction for e in registry.models},
        priority_scores={e.public_id: _f(e.metrics.get("oou_stressed_sharpe")) for e in registry.models},
        prune=len(capital_pool_ids) > grad_pol.sandbox_min_models,
    )
    blended: dict[str, float] = {}
    for pid, share in shares.items():
        for coin, w in unit_weights_by_model.get(pid, {}).items():
            blended[coin] = blended.get(coin, 0.0) + share * w

    for item in model_summaries:
        pid = str(item["public_id"])
        item["ensemble_share"] = float(shares.get(pid, 0.0))

    net_gross = sum(abs(v) for v in blended.values())
    indiv_gross = sum(shares.values())  # each model vector has unit gross 1.0
    netting_pct = max(0.0, min(100.0, (1.0 - net_gross / max(indiv_gross, _EPS)) * 100.0)) if indiv_gross > _EPS else 0.0

    weights_out: dict[str, float] = {}
    alpha_bps: dict[str, float] = {}
    max_abs = max((abs(v) for v in blended.values()), default=0.0)
    for coin, val in blended.items():
        if math.isfinite(val) and abs(val) > 1e-8:
            weights_out[coin] = float(val)
            rel_conv = min(1.0, abs(val) / max(max_abs, 1e-6))
            est_bps = (12.0 + 28.0 * rel_conv) * (1.0 if val > 0.0 else -1.0)
            alpha_bps[coin] = round(est_bps, 2)

    _persist_tracker(tracker_path, tracker_models, now_ms=now_ms)

    snap = PromotedAlphaPoolSnapshot(
        weights=weights_out,
        alpha_bps_by_coin=alpha_bps,
        total_models=len(registry.models),
        active_models=len(unit_weights_by_model),
        quarantined_models=quarantined_count,
        retired_models=retired_count,
        tier_counts=tier_counts,
        internal_netting_pct=round(netting_pct, 2),
        bars_used=bars_used,
        coins_used=coins_used,
        last_replenished_date_utc=registry.last_replenished_date_utc,
        registry_updated_at_utc=registry.updated_at_utc,
        model_summaries=model_summaries,
        integrity_errors=list(registry.integrity_errors),
        capital_eligible_models=len(shares),
        shadow_isolated_from_capital=shadow_isolated,
    )

    if summary_path is not None:
        _atomic_write_json(
            summary_path,
            {
                "schema": "hl_promoted_alpha_pool_summary_v1",
                "updated_at_utc": _fmt_iso_utc(now_ms),
                "last_replenished_date_utc": snap.last_replenished_date_utc,
                "registry_updated_at_utc": snap.registry_updated_at_utc,
                "total_models": snap.total_models,
                "capital_eligible_models": snap.capital_eligible_models,
                "shadow_isolated_from_capital": snap.shadow_isolated_from_capital,
                **_model_count_fields(snap.model_summaries, include_active=True),
                "tier_counts": snap.tier_counts,
                "internal_netting_pct": snap.internal_netting_pct,
                "pruning_summary": pruning_summary,
                "bars_used": snap.bars_used,
                "coins_used": snap.coins_used,
                "policy": asdict(registry.policy),
                "evaluation_ms": round((time.monotonic() - eval_started) * 1000),
                "integrity_errors": snap.integrity_errors,
                "models": snap.model_summaries,
            },
        )
    return snap


def _parse_iso_utc(raw: str | None) -> datetime | None:
    text = str(raw or "").strip()
    if not text:
        return None
    try:
        dt = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        return None
    return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)


def _opt_finite_float(val: object) -> float | None:
    if val is None or isinstance(val, bool) or type(val).__name__ in ("bool", "bool_"):
        return None
    try:
        x = float(val)  # type: ignore[arg-type]
    except (TypeError, ValueError, OverflowError):
        return None
    return x if math.isfinite(x) else None


# Validation window for the worst drawdown in the graduation gate (14 days).
DRAWDOWN_WINDOW_MS = 14 * 24 * MS_PER_HOUR


def _read_sleeve_tick_metrics(ticks_path: Path) -> dict[str, Any]:
    """Compute causal clean live hours, tick count, annualized Sharpe, and trailing DD from ``ticks.parquet``."""
    empty: dict[str, Any] = {
        "clean_live_hours": 0.0,
        "elapsed_hours": 0.0,
        "obs_count": 0,
        "sharpe": None,
        "trailing_dd_pct": None,
    }
    df = read_parquet_cached(ticks_path)
    if df is None or df.empty:
        return empty
    from hl_quant.autopilot.sleeve_quality import _epoch_start_equity_from_ticks

    empty["epoch_start_equity_usd"] = _epoch_start_equity_from_ticks(df, ticks_path)
    ts_col = next((c for c in ("tick_ms", "ts_ms", "tick_hour_ms") if c in df.columns), None)
    eq_col = next((c for c in ("equity_usd", "net_equity_usd", "gross_equity_usd") if c in df.columns), None)
    if ts_col is None or eq_col is None:
        return empty

    work = df.copy()
    if "nav_guard_triggered" in work.columns:
        work = work[~work["nav_guard_triggered"].fillna(False).astype(bool)]
    work["_ts"] = pd.to_numeric(work[ts_col], errors="coerce")
    work["_eq"] = pd.to_numeric(work[eq_col], errors="coerce")
    work = work.dropna(subset=["_ts", "_eq"])
    work = work[np.isfinite(work["_ts"]) & np.isfinite(work["_eq"]) & (work["_eq"] > 0.0)]
    work = work.sort_values("_ts", kind="stable")
    work = work.drop_duplicates(subset=["_ts"], keep="last")
    # Trim leading idle 0-model ticks prior to first active traded bar so pre-promotion empty ticks
    # cannot inflate live hours or dilute realized Sharpe with zero-exposure bars.
    if "open_positions" in work.columns or "gross_notional_usd" in work.columns:
        pos_s = pd.to_numeric(work["open_positions"], errors="coerce").fillna(0.0) if "open_positions" in work.columns else pd.Series(0.0, index=work.index)
        ntl_s = pd.to_numeric(work["gross_notional_usd"], errors="coerce").fillna(0.0) if "gross_notional_usd" in work.columns else pd.Series(0.0, index=work.index)
        active_mask = (pos_s > 0.0) | (ntl_s > 0.0)
        if not active_mask.any():
            return empty
        first_active_idx = int(np.flatnonzero(active_mask.to_numpy())[0])
        work = work.iloc[first_active_idx:]
    if len(work) < 2:
        return empty

    ts_arr = work["_ts"].to_numpy(dtype=float)
    eq_arr = work["_eq"].to_numpy(dtype=float)
    elapsed_hours = max(0.0, float((ts_arr[-1] - ts_arr[0]) / float(MS_PER_HOUR)))

    # Drawdown: the current loss from the all-time peak, so a loss is never forgiven before it
    # is recovered, and the worst drawdown inside the trailing validation window. The pool's
    # membership changes daily, so an all-time maximum of a recovered scar would latch forever.
    peaks = np.maximum.accumulate(eq_arr)
    dds = np.where(peaks > _EPS, (1.0 - eq_arr / peaks) * 100.0, 0.0)
    in_window = ts_arr >= ts_arr[-1] - DRAWDOWN_WINDOW_MS
    win_eq = eq_arr[in_window]
    win_peaks = np.maximum.accumulate(win_eq)
    win_dds = np.where(win_peaks > _EPS, (1.0 - win_eq / win_peaks) * 100.0, 0.0)
    trailing_dd_pct = round(max(0.0, float(dds[-1]), float(np.max(win_dds))), 4) if len(dds) else 0.0

    # Clean live step hours (cap each gap at 2h so outages cannot spoof elapsed proof)
    step_rets: list[float] = []
    step_dts: list[float] = []
    clean_live_hours = 0.0
    for idx in range(1, len(ts_arr)):
        dt_h = (ts_arr[idx] - ts_arr[idx - 1]) / float(MS_PER_HOUR)
        if not math.isfinite(dt_h) or dt_h <= 0.0:
            continue
        if dt_h >= 0.45 and eq_arr[idx - 1] > _EPS:
            ret = (eq_arr[idx] / eq_arr[idx - 1]) - 1.0
            if math.isfinite(ret):
                clean_live_hours += min(dt_h, 2.0)
                step_rets.append(float(ret))
                step_dts.append(min(dt_h, 24.0))

    sharpe: float | None = None
    if len(step_rets) >= 24:
        r_np = np.asarray(step_rets, dtype=float)
        dt_np = np.asarray(step_dts, dtype=float)
        sd = _risk_scale(r_np)
        if sd > _EPS and math.isfinite(sd):
            med_dt = max(0.5, float(np.median(dt_np)))
            sr = (float(np.mean(r_np)) / sd) * math.sqrt(8760.0 / med_dt)
            if math.isfinite(sr):
                sharpe = round(sr, 4)

    return {
        "clean_live_hours": round(min(elapsed_hours, clean_live_hours), 2),
        "elapsed_hours": round(elapsed_hours, 2),
        "obs_count": len(step_rets),
        "latest_tick_ms": int(ts_arr[-1]),
        "epoch_start_equity_usd": empty["epoch_start_equity_usd"],
        "sharpe": sharpe,
        "trailing_dd_pct": trailing_dd_pct,
    }


def evaluate_promoted_pool_graduation(
    pool_summary: Mapping[str, Any] | None,
    sleeve_info: Mapping[str, Any] | None,
    *,
    policy: PromotedPoolGraduationPolicy | None = None,
    tick_metrics: Mapping[str, Any] | None = None,
    autopilot_actual_weight_pct: float | None = None,
    autopilot_target_weight_pct: float | None = None,
) -> dict[str, Any]:
    """Evaluate strict fail-closed 3-stage Autopilot graduation: ``shadow`` (0%) -> ``sandbox`` -> ``core``.

    Single source of truth shared between :mod:`hl_quant.hl_autopilot`, `/api/v1/promoted-alphas`,
    `/api/v1/overview`, and `/metrics`. Missing, stale, non-finite, underwater, or integrity-failed
    inputs always fail closed to ``shadow`` (``cap_weight = 0.0``).
    """
    pol = policy if policy is not None else load_promoted_pool_graduation_policy()
    s_info = sleeve_info if isinstance(sleeve_info, Mapping) else {}
    p_doc = pool_summary if isinstance(pool_summary, Mapping) else {}

    # 1. Integrity errors (any error immediately forces fail-closed shadow 0%)
    integrity_errors: list[str] = []
    for src_errs in (p_doc.get("integrity_errors"), s_info.get("pool_integrity_errors")):
        if isinstance(src_errs, (list, tuple)):
            for err in src_errs:
                txt = str(err).strip()
                if txt and txt not in integrity_errors:
                    integrity_errors.append(txt)

    # 2. Active non-quarantined live-signal models by effective tier
    models_raw = p_doc.get("models")
    policy_raw = p_doc.get("policy")
    share_limit = _opt_finite_float(policy_raw.get("max_single_model_share")) if isinstance(policy_raw, Mapping) else None
    max_share: float | None = None
    allocation_ok = True
    shares_valid_except_shadow = True
    only_shadow_unisolated = False
    if isinstance(models_raw, list) and len(models_raw) > 0:
        live_models = [
            m
            for m in models_raw
            if isinstance(m, Mapping)
            and not bool(m.get("quarantined"))
            and not bool(m.get("capacity_excluded"))
            and str(m.get("status") or "active").lower() not in ("retired", "quarantined")
            and bool(m.get("active_signal"))
        ]
        if share_limit is not None:
            shares = [_opt_finite_float(m.get("ensemble_share")) for m in live_models]
            valid_shares = [v for v in shares if v is not None and v >= 0]
            max_share = max(valid_shares, default=0.0)
            n_alloc = sum(1 for v in valid_shares if v > _EPS)
            eff_lim = max(share_limit, 1.0 / n_alloc) if max(2, pol.sandbox_min_models) <= n_alloc <= 3 else share_limit
            # Accept exact 4-decimal serialized boundary (e.g. 1/3 -> 0.3333/0.3334, 1/6 -> 0.1667).
            at_or_below_limit = max_share <= (math.ceil(eff_lim * 1e4) / 1e4 + _EPS if n_alloc == 3 else eff_lim + 1e-6) or max_share == round(eff_lim, 4)
            shares_valid_except_shadow = (
                len(valid_shares) == len(live_models)
                and abs(sum(valid_shares) - 1.0) <= 0.00005 * len(valid_shares) + _EPS
                and at_or_below_limit
            )
            only_shadow_unisolated = shares_valid_except_shadow and not all(
                not v or r.get("effective_tier") in ("sandbox", "core") for r, v in zip(live_models, shares, strict=True)
            )
            allocation_ok = shares_valid_except_shadow and not only_shadow_unisolated
        active_models = len(live_models)
        sandbox_or_core_models = sum(
            1 for m in live_models if str(m.get("effective_tier") or "shadow").lower() in ("sandbox", "core")
        )
        core_models = sum(
            1 for m in live_models if str(m.get("effective_tier") or "shadow").lower() == "core"
        )
        quarantined_models = sum(
            1 for m in models_raw if isinstance(m, Mapping) and bool(m.get("quarantined"))
        )
    else:
        active_models = max(0, int(_f(s_info.get("pool_active_models"), _f(p_doc.get("active_models"), 0.0))))
        core_models = max(0, int(_f(s_info.get("pool_core_active_models"), 0.0)))
        sandbox_only = max(0, int(_f(s_info.get("pool_sandbox_active_models"), 0.0)))
        sandbox_or_core_models = min(active_models, max(core_models, sandbox_only + core_models))
        core_models = min(sandbox_or_core_models, core_models)
        quarantined_models = max(0, int(_f(s_info.get("pool_quarantined_models"), _f(p_doc.get("quarantined_models"), 0.0))))

    # 3. Sleeve equity, open positions, BTC beta, drawdown, clean live hours, and live Sharpe
    equity_usd = _opt_finite_float(s_info.get("equity_usd"))
    starting_capital_usd = _opt_finite_float(s_info.get("starting_capital_usd"))
    epoch_start_eq = max(
        (v for v in (
            _opt_finite_float(s_info.get("epoch_start_equity_usd")),
            _opt_finite_float((tick_metrics or {}).get("epoch_start_equity_usd")),
        ) if v is not None and v > 0.0),
        default=None,
    )

    pos_raw = s_info.get("positions_count")
    if pos_raw is not None:
        positions_count = max(0, int(_f(pos_raw, 0.0)))
    elif isinstance(s_info.get("positions"), Mapping):
        positions_count = len(s_info["positions"])
    else:
        positions_count = 0

    net_btc_beta = _opt_finite_float(s_info.get("net_btc_beta"))

    raw_state_dd = s_info.get("trailing_dd_pct")
    if raw_state_dd is not None and _opt_finite_float(raw_state_dd) is None:
        # Explicit non-finite DD field -> fail closed
        trailing_dd_pct: float | None = None
    else:
        dd_candidates: list[float] = []
        state_dd_val = _opt_finite_float(raw_state_dd)
        if state_dd_val is not None:
            dd_candidates.append(abs(state_dd_val))
        tm_dd = _opt_finite_float(tick_metrics.get("trailing_dd_pct")) if isinstance(tick_metrics, Mapping) else None
        if tm_dd is not None:
            dd_candidates.append(abs(tm_dd))
        rets_for_dd = s_info.get("returns")
        # The returns replay the same ticks.parquet without timestamps, so it can only give the
        # all-time maximum. It is the fallback when the windowed tick metrics are unavailable.
        if tm_dd is None and isinstance(rets_for_dd, (list, tuple)) and rets_for_dd:
            eq_curve = 1.0
            peak_curve = 1.0
            ret_dd_max = 0.0
            for rv in rets_for_dd:
                rv_f = _opt_finite_float(rv)
                if rv_f is None:
                    continue
                eq_curve *= max(1e-6, 1.0 + rv_f)
                peak_curve = max(peak_curve, eq_curve)
                ret_dd_max = max(ret_dd_max, (1.0 - eq_curve / peak_curve) * 100.0)
            if all(_opt_finite_float(r) is not None for r in rets_for_dd):
                dd_candidates.append(ret_dd_max)
        trailing_dd_pct = max(dd_candidates) if dd_candidates else None

    # Clean live hours & observation count
    obs_count: int | None = None
    sleeve_live_hours = 0.0
    sleeve_sharpe: float | None = None
    if isinstance(tick_metrics, Mapping) and tick_metrics:
        sleeve_live_hours = max(0.0, _f(tick_metrics.get("clean_live_hours"), 0.0))
        obs_count = max(0, int(_f(tick_metrics.get("obs_count"), 0.0)))
        sleeve_sharpe = _opt_finite_float(tick_metrics.get("sharpe"))
    else:
        rets_raw = s_info.get("returns")
        dts_raw = s_info.get("returns_dt_hours")
        if isinstance(rets_raw, (list, tuple)) and len(rets_raw) > 0:
            clean_rets = [float(x) for x in rets_raw if _opt_finite_float(x) is not None]
            obs_count = len(clean_rets)
            if isinstance(dts_raw, (list, tuple)) and len(dts_raw) == len(rets_raw):
                clean_pairs = [
                    (float(r), float(d)) for r, d in zip(rets_raw, dts_raw, strict=True)
                    if _opt_finite_float(r) is not None and _f(d, 0.0) >= 0.45
                ]
                clean_dts = [d for _, d in clean_pairs]
                clean_rets = [r for r, _ in clean_pairs]
                obs_count = len(clean_rets)
                sleeve_live_hours = round(sum(min(d, 2.0) for d in clean_dts if d > 0.0), 2)
                elapsed_days_v = _opt_finite_float(s_info.get("elapsed_days"))
                if elapsed_days_v is not None and elapsed_days_v > 0.0:
                    sleeve_live_hours = round(min(sleeve_live_hours, elapsed_days_v * 24.0), 2)
                if len(clean_rets) >= 24:
                    r_np = np.asarray(clean_rets, dtype=float)
                    dt_pos = [d for d in clean_dts if d > 0.0]
                    sd = _risk_scale(r_np)
                    if sd > _EPS and math.isfinite(sd) and dt_pos:
                        med_dt = max(0.5, float(np.median(dt_pos)))
                        sr = (float(np.mean(r_np)) / sd) * math.sqrt(8760.0 / med_dt)
                        if math.isfinite(sr):
                            sleeve_sharpe = round(sr, 4)
            else:
                # Fallback to explicit sleeve_live_hours when returns_dt_hours is omitted
                explicit_h = _opt_finite_float(s_info.get("sleeve_live_hours"))
                if explicit_h is not None and explicit_h > 0.0:
                    sleeve_live_hours = round(explicit_h, 2)
                elif obs_count > 0:
                    sleeve_live_hours = float(obs_count)
                if len(clean_rets) >= 24:
                    r_np = np.asarray(clean_rets, dtype=float)
                    sd = _risk_scale(r_np)
                    if sd > _EPS and math.isfinite(sd):
                        sr = (float(np.mean(r_np)) / sd) * math.sqrt(8760.0)
                        if math.isfinite(sr):
                            sleeve_sharpe = round(sr, 4)
        else:
            explicit_h = _opt_finite_float(s_info.get("sleeve_live_hours"))
            if explicit_h is not None and explicit_h > 0.0:
                sleeve_live_hours = round(explicit_h, 2)
            explicit_obs = s_info.get("sleeve_obs_count")
            if explicit_obs is not None:
                obs_count = max(0, int(_f(explicit_obs, 0.0)))

    if sleeve_sharpe is None and not tick_metrics:
        sleeve_sharpe = _opt_finite_float(s_info.get("sleeve_sharpe"))

    # 4. Evaluate Sandbox (48h+) and Core (168h+) gates strictly fail-closed
    sleeve_tstat = live_tstat(sleeve_sharpe, sleeve_live_hours)

    def _check_gates(
        *,
        min_models_tier: int,
        models_at_tier: int,
        tier_label: str,
        min_hours: float,
        min_sharpe: float,
        min_tstat: float,
        max_dd_pct: float,
        max_abs_beta: float,
    ) -> dict[str, str | None]:
        # A single result per check drives both the allocation decision and the public breakdown.
        gates: dict[str, str | None] = {}
        gates["integrity"] = f"integrity_errors:{len(integrity_errors)}" if integrity_errors else None
        gates["active_models"] = (
            f"active_models:{active_models}<{pol.min_active_models}" if active_models < pol.min_active_models else None
        )
        gates["tier_models"] = (
            f"{tier_label}_models:{models_at_tier}<{min_models_tier}" if models_at_tier < min_models_tier else None
        )
        if share_limit is not None:
            if allocation_ok and max_share is not None:
                gates["concentration"] = None
            elif only_shadow_unisolated:
                gates["concentration"] = "shadow_models_unisolated"
            else:
                gates["concentration"] = "invalid_model_allocation"
        gates["positions"] = "no_open_positions" if positions_count <= 0 else None
        gates["equity"] = None
        if equity_usd is None or starting_capital_usd is None or starting_capital_usd <= 0.0:
            gates["equity"] = "missing_sleeve_equity"
        elif equity_usd <= starting_capital_usd:
            gates["equity"] = "equity_not_above_start"
        elif epoch_start_eq is not None and equity_usd <= epoch_start_eq:
            gates["equity"] = "equity_not_above_epoch_start"
        gates["live_hours"] = f"live_hours:{sleeve_live_hours:.1f}h<{min_hours:.0f}h" if sleeve_live_hours < min_hours else None
        min_obs_req = max(24, int(min_hours * 0.75))
        gates["clean_obs"] = f"clean_obs:{obs_count or 0}<{min_obs_req}" if (obs_count or 0) < min_obs_req else None
        gates["sharpe"] = "sharpe_unavailable" if sleeve_sharpe is None else (
            f"sharpe:{sleeve_sharpe:.2f}<{min_sharpe:.2f}" if sleeve_sharpe < min_sharpe else None
        )
        # A Sharpe over a few days is noise; capital needs the mean to stand min_tstat errors above 0.
        gates["evidence"] = "tstat_unavailable" if sleeve_tstat is None else (
            f"tstat:{sleeve_tstat:.2f}<{min_tstat:.2f}" if sleeve_tstat < min_tstat else None
        )
        gates["drawdown"] = "dd_unavailable" if trailing_dd_pct is None else (
            f"dd:{trailing_dd_pct:.2f}%>={max_dd_pct:.1f}%" if trailing_dd_pct >= max_dd_pct else None
        )
        gates["btc_beta"] = "btc_beta_unavailable" if net_btc_beta is None else (
            f"btc_beta:|{net_btc_beta:.2f}|>{max_abs_beta:.2f}" if abs(net_btc_beta) > max_abs_beta else None
        )
        return gates

    sandbox_checks = _check_gates(
        min_models_tier=pol.sandbox_min_models,
        models_at_tier=sandbox_or_core_models,
        tier_label="sandbox",
        min_hours=pol.sandbox_min_hours,
        min_sharpe=pol.sandbox_min_sharpe,
        min_tstat=pol.sandbox_min_tstat,
        max_dd_pct=pol.sandbox_max_dd_pct,
        max_abs_beta=pol.sandbox_max_abs_btc_beta,
    )
    core_checks = _check_gates(
        min_models_tier=pol.core_min_models,
        models_at_tier=core_models,
        tier_label="core",
        min_hours=pol.core_min_hours,
        min_sharpe=pol.core_min_sharpe,
        min_tstat=pol.core_min_tstat,
        max_dd_pct=pol.core_max_dd_pct,
        max_abs_beta=pol.core_max_abs_btc_beta,
    )

    sandbox_reasons = [r for r in sandbox_checks.values() if r]
    core_reasons = [r for r in core_checks.values() if r]
    if pol.sandbox_weight_cap <= 0.0 and pol.core_weight_cap <= 0.0:
        stage = "shadow"
        stage_code = 0
        cap_weight = 0.0
        next_stage: str | None = None
        next_cap_pct: float | None = None
        blocking_reasons = ["graduation_disabled"]
        progress_pct = 0.0
    elif not sandbox_reasons and not core_reasons and pol.core_weight_cap > 0.0:
        stage = "core"
        stage_code = 2
        cap_weight = pol.core_weight_cap
        next_stage = None
        next_cap_pct = None
        blocking_reasons = []
        progress_pct = 100.0
    elif not sandbox_reasons and pol.sandbox_weight_cap > 0.0:
        stage = "sandbox"
        stage_code = 1
        cap_weight = pol.sandbox_weight_cap
        next_stage = "core" if pol.core_weight_cap > pol.sandbox_weight_cap else None
        next_cap_pct = round(pol.core_weight_cap * 100.0, 2) if next_stage else None
        blocking_reasons = core_reasons if next_stage else []
    else:
        stage = "shadow"
        stage_code = 0
        cap_weight = 0.0
        next_stage = "sandbox" if pol.sandbox_weight_cap > 0.0 else None
        next_cap_pct = round(pol.sandbox_weight_cap * 100.0, 2) if next_stage else None
        blocking_reasons = sandbox_reasons

    checks = core_checks if stage == "core" or next_stage == "core" else sandbox_checks
    if blocking_reasons == ["graduation_disabled"]:
        checks = {**checks, "disabled": "graduation_disabled"}
    else:
        progress_pct = round(100.0 * sum(v is None for v in checks.values()) / len(checks), 1)
    # Preserve the compact v1 telemetry for funds without a registered pool sleeve.
    # No observations exist in that state and allocation is always zero.
    has_pool = bool(p_doc or s_info or tick_metrics)
    if not has_pool:
        progress_pct = 0.0
        trailing_dd_pct = 0.0
        blocking_reasons = [r for r in blocking_reasons if not r.startswith(("dd_unavailable", "clean_obs:"))]
    details = {
        "gate_results": {key: value is None for key, value in checks.items()},
        "obs_count": obs_count,
        "epoch_start_equity_usd": epoch_start_eq,
        "max_model_share": max_share,
        "max_single_model_share": share_limit,
        **({"concentration_within_limit": bool(shares_valid_except_shadow)} if share_limit is not None and max_share is not None else {}),
    }
    return {
        **(details if has_pool else {}),
        "stage": stage,
        "stage_code": stage_code,
        "cap_weight": round(cap_weight, 4),
        "cap_weight_pct": round(cap_weight * 100.0, 2),
        "autopilot_actual_weight_pct": (
            round(float(autopilot_actual_weight_pct), 2) if autopilot_actual_weight_pct is not None else None
        ),
        "autopilot_target_weight_pct": (
            round(float(autopilot_target_weight_pct), 2) if autopilot_target_weight_pct is not None else None
        ),
        "active_models": active_models,
        "sandbox_or_core_active_models": sandbox_or_core_models,
        "core_active_models": core_models,
        "quarantined_models": quarantined_models,
        "sleeve_live_hours": round(sleeve_live_hours, 2),
        "sleeve_sharpe": sleeve_sharpe,
        "sleeve_tstat": sleeve_tstat,
        "trailing_dd_pct": round(trailing_dd_pct, 4) if trailing_dd_pct is not None else None,
        "net_btc_beta": net_btc_beta,
        "equity_usd": round(equity_usd, 2) if equity_usd is not None else None,
        "starting_capital_usd": round(starting_capital_usd, 2) if starting_capital_usd is not None else None,
        "positions_count": positions_count,
        "next_stage": next_stage,
        "next_stage_cap_weight_pct": next_cap_pct,
        "progress_pct": progress_pct,
        "blocking_reasons": blocking_reasons,
        "sandbox_thresholds": {
            "cap_weight_pct": round(pol.sandbox_weight_cap * 100.0, 2),
            "min_active_models": pol.min_active_models,
            "min_models": pol.sandbox_min_models,
            "min_hours": pol.sandbox_min_hours,
            **({"min_observations": max(24, int(pol.sandbox_min_hours * 0.75))} if has_pool else {}),
            "min_sharpe": pol.sandbox_min_sharpe,
            "min_tstat": pol.sandbox_min_tstat,
            "max_dd_pct": pol.sandbox_max_dd_pct,
            "max_abs_btc_beta": pol.sandbox_max_abs_btc_beta,
        },
        "core_thresholds": {
            "cap_weight_pct": round(pol.core_weight_cap * 100.0, 2),
            "min_active_models": pol.min_active_models,
            "min_models": pol.core_min_models,
            "min_hours": pol.core_min_hours,
            **({"min_observations": max(24, int(pol.core_min_hours * 0.75))} if has_pool else {}),
            "min_sharpe": pol.core_min_sharpe,
            "min_tstat": pol.core_min_tstat,
            "max_dd_pct": pol.core_max_dd_pct,
            "max_abs_btc_beta": pol.core_max_abs_btc_beta,
        },
    }


def _read_autopilot_pool_weights(data_root: Path) -> tuple[float | None, float | None, bool]:
    """Read current Autopilot actual & target weight (%) for ``promoted_alpha_pool_paper``."""
    ap_raw = _read_json_dict(portfolio_store(data_root).state)
    if not ap_raw:
        return None, None, False
    from hl_quant.autopilot.risk_budget import QUARANTINE

    telemetry = ap_raw.get("risk_telemetry")
    blocked = bool(
        isinstance(telemetry, Mapping) and telemetry.get("loss_budget")
        and "promoted_alpha_pool_paper" in QUARANTINE
    )
    act_map = ap_raw["actual_weights"] if isinstance(ap_raw.get("actual_weights"), Mapping) else {}
    tgt_map = ap_raw["target_weights"] if isinstance(ap_raw.get("target_weights"), Mapping) else {}
    act_pct = _f(act_map.get("promoted_alpha_pool_paper"), 0.0) * 100.0
    tgt_pct = _f(tgt_map.get("promoted_alpha_pool_paper"), 0.0) * 100.0
    if act_pct <= 0.0 and tgt_pct <= 0.0 and isinstance(ap_raw.get("sleeves"), list):
        for row in ap_raw["sleeves"]:
            if isinstance(row, Mapping) and str(row.get("name") or "") == "promoted_alpha_pool_paper":
                act_pct = _f(row.get("actual_weight_pct"), act_pct)
                tgt_pct = _f(row.get("target_weight_pct"), tgt_pct)
                break
    return round(max(0.0, act_pct), 2), round(max(0.0, tgt_pct), 2), blocked


CALIBRATION_MIN_LIVE_HOURS = 24.0


def _pearson(xs: Sequence[float], ys: Sequence[float]) -> float | None:
    if len(xs) < 3:
        return None
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    sxx = sum((x - mx) ** 2 for x in xs)
    syy = sum((y - my) ** 2 for y in ys)
    if sxx <= _EPS or syy <= _EPS:
        return None
    return round(sum((x - mx) * (y - my) for x, y in zip(xs, ys, strict=True)) / math.sqrt(sxx * syy), 4)


def research_live_calibration(models: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Does research rank models the way live trading does? Pearson correlation of each research
    metric with the live return of every non-retired model with a day or more of live history."""
    live = [
        m for m in models
        if str(m.get("status") or "") != "retired"
        and _f(m.get("live_hours"), 0.0) >= CALIBRATION_MIN_LIVE_HOURS
        and _opt_finite_float(m.get("live_total_return_pct")) is not None
    ]
    returns = [float(m["live_total_return_pct"]) for m in live]
    out: dict[str, Any] = {
        "min_live_hours": CALIBRATION_MIN_LIVE_HOURS,
        "models": len(live),
        "mean_live_return_pct": round(sum(returns) / len(returns), 4) if returns else None,
        "positive_live_models": sum(1 for r in returns if r > 0.0),
        "median_live_hours": round(sorted(_f(m.get("live_hours")) for m in live)[len(live) // 2], 2) if live else None,
    }
    for key, metric in (("oou_sharpe", "oou_stressed_sharpe"), ("t0_sharpe", "t0_stressed_sharpe"),
                        ("forward_1d", "forward_1d_return_pct")):
        pairs = [
            (float(x), float(m["live_total_return_pct"]))
            for m in live
            if (x := _opt_finite_float(m.get(metric))) is not None
        ]
        out[f"corr_{key}_vs_live"] = _pearson([a for a, _ in pairs], [b for _, b in pairs])
    corr = out["corr_oou_sharpe_vs_live"]
    out["research_predicts_live"] = bool(corr is not None and corr >= 0.2 and len(live) >= 10)
    return out


def _evidence_thresholds(policy: PromotedAlphaPolicy) -> dict[str, float]:
    return {
        "sandbox_min_hours": float(policy.live_promote_sandbox_min_hours),
        "sandbox_min_tstat": float(policy.live_promote_sandbox_min_tstat),
        "core_min_hours": float(policy.live_promote_core_min_hours),
        "core_min_tstat": core_tstat_threshold(policy),
        "max_direction_share": float(policy.max_direction_share),
    }


def _read_autopilot_pool_cum_pnl(data_root: Path) -> float | None:
    """What the pool has earned or lost for the fund since inception (Autopilot's own ledger)."""
    ap_raw = _read_json_dict(portfolio_store(data_root).state)
    pnl = ap_raw.get("sleeve_cum_pnl_usd") if ap_raw else None
    return round(_f(pnl.get("promoted_alpha_pool_paper"), 0.0), 2) if isinstance(pnl, Mapping) else None


def build_promoted_alphas_view(
    data_root: Path,
    *,
    registry_dir: str | Path | None = None,
    tick_metrics: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build the unified read-only payload for `/api/v1/promoted-alphas`, `/api/v1/overview`, and metrics.

    Merges live worker tracking from ``hl_promoted_alpha_pool_paper/pool_summary.json`` with the
    Git-bundled ``config/promoted_alphas/registry.json`` so freshly deployed daily promotions
    or retirements appear immediately instead of waiting up to 59 minutes for the next hourly ``:12`` tick.
    """
    sleeve_dir = data_root / "hl_promoted_alpha_pool_paper"
    summary_raw = _read_json_dict(sleeve_dir / "pool_summary.json")
    summary: dict[str, Any] | None = summary_raw if summary_raw else None
    sleeve_raw = _read_json_dict(sleeve_dir / "state.json")
    sleeve_state: dict[str, Any] | None = sleeve_raw if sleeve_raw else None
    if tick_metrics is None:
        tick_metrics = _read_sleeve_tick_metrics(sleeve_dir / "ticks.parquet")
    ap_act_pct, ap_tgt_pct, policy_blocked = _read_autopilot_pool_weights(data_root)
    fund_contribution = {
        "actual_weight_pct": ap_act_pct,
        "target_weight_pct": ap_tgt_pct,
        "cum_pnl_usd": _read_autopilot_pool_cum_pnl(data_root),
        "policy_blocked": policy_blocked,
    }

    sleeve_equity_usd = sleeve_state.get("equity_usd") if sleeve_state else None
    sleeve_total_return_pct = sleeve_state.get("total_return_pct") if sleeve_state else None
    if sleeve_total_return_pct is None and sleeve_state:
        eq_v = _opt_finite_float(sleeve_state.get("equity_usd"))
        start_v = _opt_finite_float(sleeve_state.get("starting_capital_usd"))
        if eq_v is not None and start_v is not None and start_v > 0.0:
            sleeve_total_return_pct = round((eq_v / start_v - 1.0) * 100.0, 4)

    reg = load_promoted_alpha_registry(registry_dir)
    registry_active = sum(m.status == "active" for m in reg.models)

    prior_by_id: dict[str, Mapping[str, Any]] = {}
    rows = summary_raw.get("models")
    if isinstance(rows, list):
        prior_by_id = {str(r["public_id"]): r for r in rows if isinstance(r, Mapping) and r.get("public_id")}
    reg_stamp = _parse_iso_utc(reg.updated_at_utc)
    worker_stamp = _parse_iso_utc(summary_raw.get("registry_updated_at_utc"))
    expected = {m.public_id: _proof_hash(m, reg.policy) for m in reg.models if m.status != "retired"}
    actual = {k: str(v.get("proof_hash") or "") for k, v in prior_by_id.items()}
    # An old result must never certify a new model under a reused public ID.
    registry_matches = (
        reg_stamp == worker_stamp and actual == expected and len(reg.models) == summary_raw.get("total_models")
        and isinstance(rows, list) and len(rows) == len(actual)
    )
    errors = list(reg.integrity_errors)
    prior_errors = summary_raw.get("integrity_errors")
    if isinstance(prior_errors, list):
        errors.extend(str(e) for e in prior_errors if e not in errors)
    now_ms = time.time() * 1000.0
    updated = _parse_iso_utc(summary_raw.get("updated_at_utc"))
    latest = _f(tick_metrics.get("latest_tick_ms"))
    if not updated or not -60_000 <= now_ms - updated.timestamp() * 1000 <= 3 * MS_PER_HOUR:
        errors.append("pool_summary_stale")
    if not latest or not -60_000 <= now_ms - latest <= 3 * MS_PER_HOUR:
        errors.append("pool_ticks_stale")
    if not registry_matches:
        errors.append("registry_pending_tick")
    elif updated and latest and abs(updated.timestamp() * 1000 - latest) > 15 * 60_000:
        errors.append("pool_tick_mismatch")
    if any(
        r.get("deferred_reason") or r.get("budget_deferred") or (r.get("runtime_failed") and not r.get("quarantined"))
        for r in prior_by_id.values()
    ):
        errors.append("evaluation_incomplete")

    # Legacy aggregate-only snapshots can still be displayed, never used for admission.
    aggregate_only = not rows and summary_raw.get("total_models") and (
        not worker_stamp or not reg_stamp or worker_stamp >= reg_stamp
    )
    if summary is not None and (registry_matches or aggregate_only):
        summary["integrity_errors"] = errors
        summary["policy"] = asdict(reg.policy)
        summary["fund_policy_blocked"] = policy_blocked
        # Source OOS metrics from the matching registry, including on the first read after an update.
        by_id = {entry.public_id: entry for entry in reg.models}
        summary["models"] = _sharpe_floor([  # 12-char proof prefix: the API redacts any 64-hex string as a private key
            *({**row, "pinned": bool(by_id[pid].pinned), "proof_hash": str(row.get("proof_hash") or "")[:12] or None,
               "forward_1d_return_pct": _first_day_return_pct(by_id[pid])} for pid, row in prior_by_id.items()),
            *(_build_model_summary(m, {}, active_signal=False) for m in reg.models if registry_matches and m.status == "retired"),
        ], min_hours=MIN_DISPLAY_SHARPE_HOURS)
        if summary["models"]:
            summary.update(_model_count_fields(summary["models"], include_active=True))
            summary["total_models"] = max(int(_f(summary.get("total_models"), 0.0)), len(summary["models"]))
        grad = evaluate_promoted_pool_graduation(
            summary,
            sleeve_state,
            tick_metrics=tick_metrics,
            autopilot_actual_weight_pct=ap_act_pct,
            autopilot_target_weight_pct=ap_tgt_pct,
        )
        return {
            **summary,
            "source": "live_pool_summary",
            "registry_active_models": registry_active,
            "sleeve_equity_usd": sleeve_equity_usd,
            "sleeve_total_return_pct": sleeve_total_return_pct,
            "graduation": grad,
            "calibration": research_live_calibration(summary["models"]),
            "evidence_thresholds": _evidence_thresholds(reg.policy),
            "fund_contribution": fund_contribution,
        }

    # Keep compatible rows for display while waiting for a tick on the new registry.
    tier_counts: dict[str, int] = {"shadow": 0, "sandbox": 0, "core": 0}
    models_out: list[dict[str, Any]] = []
    for m in reg.models:
        raw_prev = prior_by_id.get(m.public_id)
        prev = raw_prev if raw_prev and raw_prev.get("proof_hash") == _proof_hash(m, reg.policy) else None
        is_retired = m.status == "retired"
        is_quar = (not is_retired) and (m.status == "quarantined" or bool(prev and prev.get("quarantined")))
        eff_tier = str(prev.get("effective_tier") or "shadow") if (prev and not is_retired) else "shadow"
        if not is_retired and not is_quar:
            tier_counts[eff_tier] = tier_counts.get(eff_tier, 0) + 1
        models_out.append(
            {
                "public_id": m.public_id,
                "name": m.name,
                "direction": m.direction,
                "pinned": bool(m.pinned),
                "registry_tier": m.tier,
                "effective_tier": eff_tier,
                "stage_verified": m.stage_verified,
                "forward_1d_return_pct": _first_day_return_pct(m),
                "promoted_at_utc": m.promoted_at_utc,
                "code_sha256": m.code_sha256[:12],
                "status": "retired" if is_retired else ("quarantined" if is_quar else m.status),
                "quarantined": is_quar,
                "quarantine_reason": (prev.get("quarantine_reason") if (prev and is_quar) else None),
                "active_signal": (bool(prev.get("active_signal")) if (prev and not is_retired and not is_quar) else False),
                "ensemble_share": (
                    float(_f(prev.get("ensemble_share"), 0.0)) if (prev and not is_retired and not is_quar) else 0.0
                ),
                "live_hours": float(_f(prev.get("live_hours"), 0.0)) if prev else 0.0,
                "live_total_return_pct": float(_f(prev.get("live_total_return_pct"), 0.0)) if prev else 0.0,
                "live_max_dd_pct": float(_f(prev.get("live_max_dd_pct"), 0.0)) if prev else 0.0,
                "live_sharpe": prev.get("live_sharpe") if prev else None,
                "live_tstat": prev.get("live_tstat") if prev else None,
                "live_btc_corr": prev.get("live_btc_corr") if prev else None,
                "t0_stressed_sharpe": m.metrics.get("t0_stressed_sharpe"),
                "t0_lag1h_sharpe": m.metrics.get("t0_lag1h_sharpe"),
                "oou_stressed_sharpe": m.metrics.get("oou_stressed_sharpe"),
                "novelty_deg": m.metrics.get("novelty_deg"),
            }
        )

    # Active count strictly reflects models contributing live signals (matching worker and Prometheus gauge).
    models_out = _sharpe_floor(models_out, min_hours=MIN_DISPLAY_SHARPE_HOURS)
    _part_fb = _model_count_fields(models_out, include_active=True)
    active_live = _part_fb.pop("active_models")
    capital_eligible = sum(1 for row in models_out if float(_f(row.get("ensemble_share"), 0.0)) > 0.0)
    merged_doc: dict[str, Any] = {
        "schema": "hl_promoted_alpha_pool_summary_v1",
        "source": "registry_synced_pending_tick" if summary is not None else "registry_manifest",
        "updated_at_utc": reg.updated_at_utc or (summary.get("updated_at_utc") if summary else None),
        "last_replenished_date_utc": reg.last_replenished_date_utc,
        "registry_updated_at_utc": reg.updated_at_utc,
        "total_models": len(reg.models),
        "active_models": active_live,
        "registry_active_models": registry_active,
        "capital_eligible_models": capital_eligible,
        "shadow_isolated_from_capital": bool(summary.get("shadow_isolated_from_capital")) if summary else False,
        **_part_fb,
        "tier_counts": tier_counts,
        "internal_netting_pct": (
            float(_f(summary.get("internal_netting_pct"), 0.0)) if (summary and active_live > 0) else 0.0
        ),
        "bars_used": int(_f(summary.get("bars_used"), 0.0)) if summary else 0,
        "coins_used": int(_f(summary.get("coins_used"), 0.0)) if summary else 0,
        "integrity_errors": errors,
        "fund_policy_blocked": policy_blocked,
        "policy": asdict(reg.policy),
        "models": models_out,
        "sleeve_equity_usd": sleeve_equity_usd,
        "sleeve_total_return_pct": sleeve_total_return_pct,
    }
    merged_doc["graduation"] = evaluate_promoted_pool_graduation(
        merged_doc,
        sleeve_state,
        tick_metrics=tick_metrics,
        autopilot_actual_weight_pct=ap_act_pct,
        autopilot_target_weight_pct=ap_tgt_pct,
    )
    merged_doc["calibration"] = research_live_calibration(models_out)
    merged_doc["evidence_thresholds"] = _evidence_thresholds(reg.policy)
    merged_doc["fund_contribution"] = fund_contribution
    return merged_doc
