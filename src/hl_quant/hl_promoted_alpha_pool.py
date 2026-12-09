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
from dataclasses import asdict, dataclass, field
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
from hl_quant import persistence_clock as pc
from hl_quant import strategy_sandbox as ss

__all__ = [
    "DEFAULT_REGISTRY_DIR",
    "PromotedAlphaEntry",
    "PromotedAlphaPolicy",
    "PromotedAlphaRegistry",
    "PromotedAlphaPoolSnapshot",
    "build_live_8feat_wide_market",
    "build_promoted_alphas_view",
    "evaluate_promoted_alpha_pool_snapshot",
    "load_promoted_alpha_registry",
    "resolve_registry_dir",
]

DEFAULT_REGISTRY_DIR = Path(__file__).resolve().parents[2] / "config" / "promoted_alphas"
MS_PER_HOUR = 3_600_000
_EPS = 1e-12
_PUBLIC_ID_RE = re.compile(r"^[a-z0-9_]{3,40}$")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_VALID_TIERS: frozenset[str] = frozenset({"shadow", "sandbox", "core"})
_VALID_STATUSES: frozenset[str] = frozenset({"active", "retired", "quarantined"})
_TIER_WEIGHT_MULT: dict[str, float] = {"core": 2.0, "sandbox": 1.5, "shadow": 1.0}
_MAX_TRACKER_RETURNS = 720  # 30d rolling hourly ring buffer per model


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
    max_single_model_share: float = 0.25
    quarantine_min_hours_dd: int = 72
    quarantine_max_dd_pct: float = 6.0
    quarantine_min_hours_sharpe: int = 168
    quarantine_min_rolling_sharpe: float = -0.50
    quarantine_max_abs_btc_corr: float = 0.28
    quarantine_max_runtime_errors: int = 3
    live_promote_sandbox_min_hours: int = 168
    live_promote_sandbox_min_sharpe: float = 0.50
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
        return cls(
            max_active_models=max(1, min(100, int(_f(raw.get("max_active_models"), defaults.max_active_models)))),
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
            live_promote_sandbox_min_hours=max(
                24, int(_f(raw.get("live_promote_sandbox_min_hours"), defaults.live_promote_sandbox_min_hours))
            ),
            live_promote_sandbox_min_sharpe=_f(
                raw.get("live_promote_sandbox_min_sharpe"), defaults.live_promote_sandbox_min_sharpe
            ),
            per_model_timeout_seconds=per_model_timeout,
            total_eval_budget_seconds=total_eval_budget,
            tracker_turnover_cost_bps=max(
                0.0, min(50.0, _f(raw.get("tracker_turnover_cost_bps"), defaults.tracker_turnover_cost_bps))
            ),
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


@dataclass(frozen=True, slots=True)
class PromotedAlphaRegistry:
    """Loaded registry metadata, validated entries, and any fail-closed integrity errors."""

    registry_dir: Path
    updated_at_utc: str | None
    last_replenished_date_utc: str | None
    policy: PromotedAlphaPolicy
    models: tuple[PromotedAlphaEntry, ...]
    integrity_errors: tuple[str, ...] = ()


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
    sd = float(np.std(r, ddof=1))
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
    if prev_sha and prev_sha != entry.code_sha256:
        return False
    consec_errs = int(_f(rec.get("consecutive_runtime_errors"), 0.0))
    return consec_errs >= policy.quarantine_max_runtime_errors


def _compute_realized_funding_rate_sum(
    rows: Sequence[Mapping[str, Any]],
    *,
    start_ms: int,
    end_ms: int,
    fallback_hourly_rate: float,
    cap_hours: float = 24.0,
) -> tuple[float, int]:
    """Sum realized hourly funding rates over crossed ``:00`` settlements in ``(start_ms, end_ms]``.

    Mirrors :func:`hl_quant.hl_xsec_alpha_paper._compute_realized_funding_rate_sum`: sums actual
    settlement rows inside the holding interval and falls back to ``fallback_hourly_rate`` only
    for crossed settlement hours missing from ``rows``.
    """
    settled_h = max(0, int(pc.settled_hours_between(start_ms, end_ms, cap_hours=cap_hours)))
    if settled_h <= 0:
        return 0.0, 0
    end_hour = int(end_ms) // MS_PER_HOUR
    start_hour = max(int(start_ms) // MS_PER_HOUR, end_hour - settled_h)
    realized_by_hour: dict[int, float] = {}
    for row in rows:
        if not isinstance(row, Mapping):
            continue
        try:
            ts = int(float(row.get("time", row.get("ts_ms", row.get("time_ms", row.get("t", 0))))))
            fr = float(row.get("fundingRate", row.get("funding_rate", row.get("rate", math.nan))))
        except (TypeError, ValueError):
            continue
        if ts <= 0 or ts <= start_ms or ts > end_ms or not math.isfinite(fr):
            continue
        nearest_h = int(round(ts / MS_PER_HOUR))
        bucket_h = nearest_h if abs(ts - nearest_h * MS_PER_HOUR) <= 300_000 else (ts // MS_PER_HOUR)
        if start_hour < bucket_h <= end_hour:
            realized_by_hour[bucket_h] = fr
    total_rate = 0.0
    for h_bucket in range(start_hour + 1, end_hour + 1):
        total_rate += realized_by_hour.get(h_bucket, fallback_hourly_rate)
    return total_rate, settled_h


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
    prev_ms = int(_f(rec.get("last_tick_ms"), 0.0))
    prev_weights = rec.get("last_weights") if isinstance(rec.get("last_weights"), dict) else {}
    prev_prices = rec.get("last_prices") if isinstance(rec.get("last_prices"), dict) else {}
    equity = max(1e-6, _f(rec.get("equity"), 1.0))
    hwm = max(equity, _f(rec.get("hwm"), 1.0))
    live_hours = max(0.0, _f(rec.get("live_hours"), 0.0))
    max_dd_pct = min(0.0, _f(rec.get("live_max_dd_pct"), 0.0))
    ret_hist = [float(x) for x in (rec.get("ret_hist") or []) if isinstance(x, (int, float)) and math.isfinite(x)]
    btc_hist = [float(x) for x in (rec.get("btc_hist") or []) if isinstance(x, (int, float)) and math.isfinite(x)]
    dt_hist = [float(x) for x in (rec.get("dt_hist") or []) if isinstance(x, (int, float)) and math.isfinite(x)]
    prev_sha = str(rec.get("code_sha256") or "").strip().lower()
    consec_errs = 0 if (prev_sha and prev_sha != entry.code_sha256) else int(_f(rec.get("consecutive_runtime_errors"), 0.0))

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

    has_holding_period = elapsed_h >= 0.45 and bool(prev_weights) and bool(prev_prices)
    is_post_quarantine_idle = (
        not prev_weights
        and not new_weights
        and (entry.status == "quarantined" or preserve_consec_errors)
    )

    if elapsed_h >= 0.45 and bool(latest_prices) and not is_post_quarantine_idle:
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
                rate_sum, _ = _compute_realized_funding_rate_sum(
                    (funding_by_coin or {}).get(coin) or (),
                    start_ms=prev_ms,
                    end_ms=now_ms,
                    fallback_hourly_rate=_f(latest_rates.get(coin), 0.0),
                    cap_hours=24.0,
                )
                if rate_sum != 0.0:
                    fund_pnl += -w * rate_sum

        net_ret = max(-0.25, min(0.25, price_pnl + fund_pnl + cost_pnl))

        btc_p0 = _f(prev_prices.get("BTC"), 0.0)
        btc_p1 = _f(latest_prices.get("BTC"), 0.0)
        btc_ret = (btc_p1 / btc_p0 - 1.0) if (btc_p0 > 0.0 and btc_p1 > 0.0) else 0.0

        equity *= max(1e-6, 1.0 + net_ret)
        hwm = max(hwm, equity)
        cur_dd_pct = (equity / hwm - 1.0) * 100.0
        max_dd_pct = min(max_dd_pct, cur_dd_pct)
        live_hours += elapsed_h
        ret_hist = (ret_hist + [round(net_ret, 8)])[-_MAX_TRACKER_RETURNS:]
        btc_hist = (btc_hist + [round(btc_ret, 8)])[-_MAX_TRACKER_RETURNS:]
        dt_hist = (dt_hist + [round(elapsed_h, 4)])[-_MAX_TRACKER_RETURNS:]
    elif not prev_weights and turnover > _EPS:
        # Initial entry from flat (or intra-hour entry): charge entry turnover cost immediately
        # without distorting live_hours or adding a zero-duration observation to ret_hist.
        entry_ret = max(-0.25, min(0.25, cost_pnl))
        equity *= max(1e-6, 1.0 + entry_ret)
        hwm = max(hwm, equity)
        cur_dd_pct = (equity / hwm - 1.0) * 100.0
        max_dd_pct = min(max_dd_pct, cur_dd_pct)

    live_sharpe, live_btc_corr = _rolling_sharpe_and_btc_corr(ret_hist, btc_hist, dt_hist)
    live_total_return_pct = (equity - 1.0) * 100.0

    # Evaluate automatic quarantine & live tier promotion
    quarantine_reason: str | None = None
    if entry.status == "quarantined":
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

    effective_tier = entry.tier
    if quarantine_reason is None and entry.tier == "shadow":
        if (
            live_hours >= policy.live_promote_sandbox_min_hours
            and live_sharpe is not None
            and live_sharpe >= policy.live_promote_sandbox_min_sharpe
            and max_dd_pct > -5.0
            and abs(live_btc_corr or 0.0) <= 0.20
        ):
            effective_tier = "sandbox"

    return {
        "public_id": entry.public_id,
        "name": entry.name,
        "direction": entry.direction,
        "code_sha256": entry.code_sha256,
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
        "live_btc_corr": live_btc_corr,
        "last_tick_ms": int(now_ms),
        "last_weights": {c: round(float(v), 6) for c, v in new_weights.items() if abs(float(v)) > 1e-6},
        "last_prices": {c: round(float(p), 8) for c, p in latest_prices.items() if p > 0.0},
        "ret_hist": ret_hist,
        "btc_hist": btc_hist,
        "dt_hist": dt_hist,
    }


def _cap_and_normalize_shares(raw_shares: dict[str, float], *, max_share: float) -> dict[str, float]:
    pos = {k: max(0.0, float(v)) for k, v in raw_shares.items() if float(v) > _EPS}
    if not pos:
        return {}
    n = len(pos)
    eff_cap = max(max_share, 1.0 / n + 1e-6) if n < int(math.ceil(1.0 / max(max_share, 1e-6))) else max_share
    shares = {k: v / sum(pos.values()) for k, v in pos.items()}
    for _ in range(10):
        capped = {k: min(v, eff_cap) for k, v in shares.items()}
        excess = 1.0 - sum(capped.values())
        if excess <= 1e-9:
            shares = capped
            break
        free = [k for k, v in capped.items() if v < eff_cap - 1e-9]
        if not free:
            total = sum(capped.values())
            shares = {k: v / total for k, v in capped.items()} if total > _EPS else capped
            break
        free_sum = sum(capped[k] for k in free)
        if free_sum <= _EPS:
            add = excess / len(free)
            for k in free:
                capped[k] += add
        else:
            for k in free:
                capped[k] += excess * (capped[k] / free_sum)
        shares = capped
    total = sum(shares.values())
    return {k: v / total for k, v in shares.items()} if total > _EPS else {}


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


def _build_model_summary(
    entry: PromotedAlphaEntry,
    rec: Mapping[str, Any],
    *,
    active_signal: bool,
    budget_deferred: bool = False,
) -> dict[str, Any]:
    eff_tier = str(rec.get("effective_tier") or entry.tier)
    is_quar = bool(rec.get("quarantined"))
    summary: dict[str, Any] = {
        "public_id": entry.public_id,
        "name": entry.name,
        "direction": entry.direction,
        "registry_tier": entry.tier,
        "effective_tier": eff_tier,
        "stage_verified": entry.stage_verified,
        "promoted_at_utc": entry.promoted_at_utc,
        "code_sha256": entry.code_sha256[:12],
        "status": str(rec.get("status") or ("quarantined" if is_quar else entry.status)),
        "quarantined": is_quar,
        "quarantine_reason": rec.get("quarantine_reason"),
        "active_signal": bool(active_signal and not is_quar),
        "ensemble_share": 0.0,
        "live_hours": _f(rec.get("live_hours"), 0.0),
        "live_total_return_pct": _f(rec.get("live_total_return_pct"), 0.0),
        "live_max_dd_pct": _f(rec.get("live_max_dd_pct"), 0.0),
        "live_sharpe": rec.get("live_sharpe"),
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
) -> PromotedAlphaPoolSnapshot:
    """Evaluate all verified models in the promoted alpha registry on live HyperCore bars."""
    registry = load_promoted_alpha_registry(registry_dir)
    market = build_live_8feat_wide_market(
        candles_by_coin,
        funding_by_coin,
        eligible_coins=eligible_coins,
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

    # Apply max_active_models strictly to runnable active entries so quarantined entries never starve healthy ones.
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

    can_eval = market is not None and coins_used >= max(4, min(min_assets, coins_used)) and bars_used >= 24
    eff_budget = (
        max(1.0, float(eval_budget_seconds))
        if eval_budget_seconds is not None
        else float(registry.policy.total_eval_budget_seconds)
    )
    eval_deadline = time.monotonic() + eff_budget

    for entry in runnable_active_entries:
        prev_rec = tracker_models.get(entry.public_id)
        if not isinstance(prev_rec, dict):
            prev_rec = {}

        remaining = eval_deadline - time.monotonic()
        if can_eval and remaining < 1.0:
            # Evaluation budget exhausted: preserve prior tracker state without fabricating runtime errors
            # so already-recorded timeout counts persist cleanly before the outer scheduler deadline.
            eff_tier = str(prev_rec.get("effective_tier") or entry.tier)
            if bool(prev_rec.get("quarantined")):
                quarantined_count += 1
            else:
                tier_counts[eff_tier] = tier_counts.get(eff_tier, 0) + 1
            model_summaries.append(_build_model_summary(entry, prev_rec, active_signal=False, budget_deferred=True))
            continue

        model_weights: dict[str, float] = {}
        runtime_error: str | None = None
        if can_eval and market is not None:
            per_call_timeout = min(registry.policy.per_model_timeout_seconds, max(1.0, remaining))
            try:
                w_df, _ = ss.run_strategy_on_wide_market(
                    entry.source,
                    market,
                    config=entry.config,
                    timeout_seconds=per_call_timeout,
                )
                aligned = (
                    w_df.reindex(index=market.hours, columns=market.coins)
                    .replace([np.inf, -np.inf], np.nan)
                    .fillna(0.0)
                )
                latest_row = aligned.iloc[-1]
                # Enforce dollar-neutrality + finite bounds defensively on live eligible bar
                vals = latest_row.to_numpy(dtype=float, copy=True)
                valid_c = np.array([eligible_prices.get(c, 0.0) > 0.0 for c in market.coins], dtype=bool)
                vals[~valid_c] = 0.0
                if int(valid_c.sum()) >= 4:
                    vals[valid_c] -= float(vals[valid_c].mean())
                    gross = float(np.sum(np.abs(vals)))
                    if gross > 1e-6:
                        unit = vals / gross
                        for c, u in zip(market.coins, unit, strict=True):
                            if abs(float(u)) > 1e-6:
                                model_weights[str(c)] = float(u)
            except (ss.StrategySandboxError, ValueError, KeyError, IndexError) as exc:
                runtime_error = f"{type(exc).__name__}:{exc}"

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
                unit_weights_by_model[entry.public_id] = model_weights
                t0_lag = _f(entry.metrics.get("t0_lag1h_sharpe"), _f(entry.metrics.get("lag1h_sharpe"), 1.0))
                tier_mult = _TIER_WEIGHT_MULT.get(eff_tier, 1.0)
                qual_mult = max(0.7, min(2.0, math.sqrt(max(t0_lag, 0.5))))
                raw_model_scores[entry.public_id] = tier_mult * qual_mult

        model_summaries.append(_build_model_summary(entry, updated_rec, active_signal=bool(model_weights)))

    shares = _cap_and_normalize_shares(raw_model_scores, max_share=registry.policy.max_single_model_share)
    blended: dict[str, float] = {}
    for pid, share in shares.items():
        for coin, w in unit_weights_by_model.get(pid, {}).items():
            blended[coin] = blended.get(coin, 0.0) + share * w

    for item in model_summaries:
        pid = str(item["public_id"])
        item["ensemble_share"] = round(float(shares.get(pid, 0.0)), 4)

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
        active_models=len(shares),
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
                "active_models": snap.active_models,
                "quarantined_models": snap.quarantined_models,
                "retired_models": snap.retired_models,
                "tier_counts": snap.tier_counts,
                "internal_netting_pct": snap.internal_netting_pct,
                "bars_used": snap.bars_used,
                "coins_used": snap.coins_used,
                "policy": asdict(registry.policy),
                "integrity_errors": snap.integrity_errors,
                "models": snap.model_summaries,
            },
        )
    return snap


def _parse_iso_utc(raw: str | None) -> datetime | None:
    if not raw:
        return None
    text = str(raw).strip()
    if not text:
        return None
    try:
        dt = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def build_promoted_alphas_view(
    data_root: Path,
    *,
    registry_dir: str | Path | None = None,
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

    sleeve_equity_usd = sleeve_state.get("equity_usd") if sleeve_state else None
    sleeve_total_return_pct = sleeve_state.get("total_return_pct") if sleeve_state else None

    reg = load_promoted_alpha_registry(registry_dir)

    summary_is_stale = False
    if summary is not None:
        summary_total = int(_f(summary.get("total_models"), 0.0))
        summary_reg_ts = str(summary.get("registry_updated_at_utc") or "").strip()
        if summary_total == 0 and bool(reg.models):
            summary_is_stale = True
        elif summary_reg_ts and reg.updated_at_utc:
            reg_dt = _parse_iso_utc(reg.updated_at_utc)
            sum_dt = _parse_iso_utc(summary_reg_ts)
            if reg_dt is not None and sum_dt is not None:
                summary_is_stale = reg_dt > sum_dt
            else:
                summary_is_stale = reg.updated_at_utc > summary_reg_ts

    if summary is not None and not summary_is_stale:
        return {
            **summary,
            "source": "live_pool_summary",
            "sleeve_equity_usd": sleeve_equity_usd,
            "sleeve_total_return_pct": sleeve_total_return_pct,
        }

    # Merge any existing live model tracker rows (for unchanged code hashes) onto the live registry.
    prior_by_id: dict[str, Mapping[str, Any]] = {}
    if summary is not None and isinstance(summary.get("models"), list):
        for row in summary["models"]:
            if isinstance(row, Mapping) and row.get("public_id"):
                prior_by_id[str(row["public_id"])] = row

    tier_counts: dict[str, int] = {"shadow": 0, "sandbox": 0, "core": 0}
    quarantined = 0
    retired = 0
    models_out: list[dict[str, Any]] = []
    for m in reg.models:
        raw_prev = prior_by_id.get(m.public_id)
        prev_sha = str(raw_prev.get("code_sha256") or "").strip() if raw_prev else ""
        prev = raw_prev if (raw_prev is not None and (not prev_sha or prev_sha == m.code_sha256[:12])) else None
        is_retired = m.status == "retired"
        is_quar = (not is_retired) and (m.status == "quarantined" or bool(prev and prev.get("quarantined")))
        eff_tier = str(prev.get("effective_tier") or m.tier) if (prev and not is_retired) else m.tier
        if is_retired:
            retired += 1
        elif is_quar:
            quarantined += 1
        else:
            tier_counts[eff_tier] = tier_counts.get(eff_tier, 0) + 1
        models_out.append(
            {
                "public_id": m.public_id,
                "name": m.name,
                "direction": m.direction,
                "registry_tier": m.tier,
                "effective_tier": eff_tier,
                "stage_verified": m.stage_verified,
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
                "live_btc_corr": prev.get("live_btc_corr") if prev else None,
                "t0_stressed_sharpe": m.metrics.get("t0_stressed_sharpe"),
                "t0_lag1h_sharpe": m.metrics.get("t0_lag1h_sharpe"),
                "oou_stressed_sharpe": m.metrics.get("oou_stressed_sharpe"),
                "novelty_deg": m.metrics.get("novelty_deg"),
            }
        )

    # Active count strictly reflects models contributing live signals (matching worker `len(shares)` and Prometheus gauge).
    active_live = sum(1 for row in models_out if bool(row["active_signal"]))
    return {
        "schema": "hl_promoted_alpha_pool_summary_v1",
        "source": "registry_synced_pending_tick" if summary is not None else "registry_manifest",
        "updated_at_utc": reg.updated_at_utc or (summary.get("updated_at_utc") if summary else None),
        "last_replenished_date_utc": reg.last_replenished_date_utc,
        "registry_updated_at_utc": reg.updated_at_utc,
        "total_models": len(reg.models),
        "active_models": active_live,
        "quarantined_models": quarantined,
        "retired_models": retired,
        "tier_counts": tier_counts,
        "internal_netting_pct": (
            float(_f(summary.get("internal_netting_pct"), 0.0)) if (summary and active_live > 0) else 0.0
        ),
        "bars_used": int(_f(summary.get("bars_used"), 0.0)) if summary else 0,
        "coins_used": int(_f(summary.get("coins_used"), 0.0)) if summary else 0,
        "integrity_errors": list(reg.integrity_errors),
        "models": models_out,
        "sleeve_equity_usd": sleeve_equity_usd,
        "sleeve_total_return_pct": sleeve_total_return_pct,
    }
