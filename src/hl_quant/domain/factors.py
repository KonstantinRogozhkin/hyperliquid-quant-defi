"""Canonical causal risk & microstructure factor store (pure domain layer).

Provides :class:`FactorSnapshot`, :class:`FactorStore`, and strictly causal closed-bar
1h OLS BTC beta computation (:func:`compute_rolling_btc_betas`) with zero network,
database, or framework dependencies.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, replace
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from hl_quant.common.io import write_json_atomic
from hl_quant.common.num import as_float, as_int, opt_finite_float
from hl_quant.domain.instruments import (
    MS_PER_HOUR,
    _extract_impact_spread_bps,
    _iter_hypercore_ctx_items,
    canonicalize_coin,
)

__all__ = [
    "FactorSnapshot",
    "compute_rolling_btc_betas",
    "FactorStore",
]


def _extract_closed_hourly_closes(
    candles: Sequence[Mapping[str, Any]],
    *,
    now_ms: int,
) -> list[tuple[int, float]]:
    """Return sorted ``(open_ms, close_px)`` strictly for closed hourly bars <= ``now_ms``."""
    cur_hour_floor = (int(now_ms) // MS_PER_HOUR) * MS_PER_HOUR
    pts: dict[int, float] = {}
    for bar in candles:
        if not isinstance(bar, Mapping):
            continue
        t_open = as_int(bar.get("t") if "t" in bar else bar.get("ts_ms"), 0)
        t_close = as_int(bar.get("T"), t_open + MS_PER_HOUR - 1)
        px = as_float(bar.get("c") if "c" in bar else bar.get("close"), 0.0)
        if t_open <= 0 or px <= 0.0:
            continue
        if t_open >= cur_hour_floor and t_close > now_ms:
            continue
        pts[t_open] = px
    return sorted(pts.items(), key=lambda x: x[0])


def compute_rolling_btc_betas(
    candles_by_coin: Mapping[str, Sequence[Mapping[str, Any]]] | None,
    coins: Iterable[str],
    *,
    now_ms: int,
    beta_lookback_hours: int = 168,
) -> dict[str, float]:
    """Compute strictly causal trailing 1h rolling OLS BTC betas for ``coins`` from closed candles."""
    if not candles_by_coin:
        return {}
    btc_series = _extract_closed_hourly_closes(candles_by_coin.get("BTC") or [], now_ms=now_ms)
    btc_ret_by_ts: dict[int, float] = {}
    for i in range(1, len(btc_series)):
        t_prev, p_prev = btc_series[i - 1]
        t_cur, p_cur = btc_series[i]
        if t_cur - t_prev == MS_PER_HOUR and p_prev > 0.0 and p_cur > 0.0:
            btc_ret_by_ts[t_cur] = math.log(p_cur / p_prev)
    if len(btc_ret_by_ts) < 24:
        return {}

    lb_beta = max(48, int(beta_lookback_hours))
    out: dict[str, float] = {}
    for coin in coins:
        if coin == "BTC":
            out["BTC"] = 1.0
            continue
        series = _extract_closed_hourly_closes(candles_by_coin.get(coin) or [], now_ms=now_ms)
        if len(series) < 26:
            continue
        coin_rets: list[tuple[int, float]] = []
        for i in range(1, len(series)):
            t_p, p_p = series[i - 1]
            t_c, p_c = series[i]
            if t_c - t_p == MS_PER_HOUR and p_p > 0.0 and p_c > 0.0:
                coin_rets.append((t_c, math.log(p_c / p_p)))
        paired_x: list[float] = []
        paired_y: list[float] = []
        for t_c, r_c in coin_rets[-lb_beta:]:
            r_b = btc_ret_by_ts.get(t_c)
            if r_b is not None:
                paired_x.append(r_b)
                paired_y.append(r_c)
        if len(paired_x) >= 24:
            x_arr = np.array(paired_x, dtype=np.float64)
            y_arr = np.array(paired_y, dtype=np.float64)
            var_x = float(np.var(x_arr))
            if var_x > 1e-12:
                cov_xy = float(np.mean((x_arr - np.mean(x_arr)) * (y_arr - np.mean(y_arr))))
                out[coin] = max(0.0, min(3.0, cov_xy / var_x))
            else:
                out[coin] = 1.0
    return out


@dataclass(frozen=True, slots=True)
class FactorSnapshot:
    """Canonical point-in-time risk & microstructure factor snapshot for one instrument."""

    symbol: str
    ts_ms: int = 0
    rolling_beta_btc: float | None = None
    sigma_1s_bps: float | None = None
    impact_spread_bps: float | None = None
    bbo_spread_bps: float | None = None
    top5_depth_usd: float | None = None
    depth_5k_ok: bool | None = None
    depth_25k_ok: bool | None = None
    l2_slip_5k_bps: float | None = None
    l2_slip_25k_bps: float | None = None
    source: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> FactorSnapshot:
        sym = canonicalize_coin(str(raw.get("symbol") or ""))
        return cls(
            symbol=sym,
            ts_ms=max(0, as_int(raw.get("ts_ms"), 0)),
            rolling_beta_btc=opt_finite_float(raw.get("rolling_beta_btc")),
            sigma_1s_bps=opt_finite_float(raw.get("sigma_1s_bps")),
            impact_spread_bps=opt_finite_float(raw.get("impact_spread_bps")),
            bbo_spread_bps=opt_finite_float(raw.get("bbo_spread_bps")),
            top5_depth_usd=opt_finite_float(raw.get("top5_depth_usd")),
            depth_5k_ok=bool(raw["depth_5k_ok"]) if raw.get("depth_5k_ok") is not None else None,
            depth_25k_ok=bool(raw["depth_25k_ok"]) if raw.get("depth_25k_ok") is not None else None,
            l2_slip_5k_bps=opt_finite_float(raw.get("l2_slip_5k_bps")),
            l2_slip_25k_bps=opt_finite_float(raw.get("l2_slip_25k_bps")),
            source=str(raw.get("source") or ""),
        )


_FACTOR_FLOAT_FIELDS: frozenset[str] = frozenset(
    {
        "rolling_beta_btc",
        "sigma_1s_bps",
        "impact_spread_bps",
        "bbo_spread_bps",
        "top5_depth_usd",
        "l2_slip_5k_bps",
        "l2_slip_25k_bps",
    }
)
_FACTOR_BOOL_FIELDS: frozenset[str] = frozenset({"depth_5k_ok", "depth_25k_ok"})


class FactorStore:
    """In-memory O(1) store for canonical risk & microstructure factors with atomic JSON persistence."""

    def __init__(self) -> None:
        self._snapshots: dict[str, FactorSnapshot] = {}

    def __len__(self) -> int:
        return len(self._snapshots)

    def __contains__(self, symbol: object) -> bool:
        if not isinstance(symbol, str):
            return False
        return symbol in self._snapshots or canonicalize_coin(symbol) in self._snapshots

    def get(self, symbol: str) -> FactorSnapshot | None:
        snap = self._snapshots.get(symbol)
        if snap is not None:
            return snap
        canon = canonicalize_coin(symbol)
        return self._snapshots.get(canon) if canon else None

    def all_snapshots(self) -> dict[str, FactorSnapshot]:
        return dict(self._snapshots)

    def update(self, symbol: str, **fields: Any) -> FactorSnapshot:
        """Merge ``fields`` into the instrument's :class:`FactorSnapshot` without clobbering untouched fields."""
        canon = canonicalize_coin(symbol)
        if not canon:
            raise ValueError("FactorStore.update requires a non-empty symbol")
        prev = self._snapshots.get(canon) or FactorSnapshot(symbol=canon)
        patch: dict[str, Any] = {}
        for k, v in fields.items():
            if k == "ts_ms":
                if v is not None:
                    patch["ts_ms"] = max(0, as_int(v, prev.ts_ms))
            elif k == "source":
                if v is not None:
                    patch["source"] = str(v)
            elif k in _FACTOR_FLOAT_FIELDS:
                patch[k] = opt_finite_float(v)
            elif k in _FACTOR_BOOL_FIELDS:
                patch[k] = None if v is None else bool(v)
            else:
                raise TypeError(f"Unknown FactorSnapshot field: {k!r}")
        updated = replace(prev, **patch)
        self._snapshots[canon] = updated
        return updated

    def get_beta(self, symbol: str, default: float = 1.0) -> float:
        snap = self.get(symbol)
        if snap is not None and snap.rolling_beta_btc is not None and math.isfinite(snap.rolling_beta_btc):
            return float(snap.rolling_beta_btc)
        return float(default)

    def get_sigma_1s_bps(self, symbol: str) -> float | None:
        snap = self.get(symbol)
        if snap is not None and snap.sigma_1s_bps is not None and math.isfinite(snap.sigma_1s_bps):
            return float(snap.sigma_1s_bps)
        return None

    def refresh_btc_betas(
        self,
        candles_by_coin: Mapping[str, Sequence[Mapping[str, Any]]] | None,
        coins: Iterable[str],
        *,
        now_ms: int,
        beta_lookback_hours: int = 168,
    ) -> dict[str, float]:
        """Compute rolling BTC OLS betas once, cache them in this store, and return the mapping."""
        betas = compute_rolling_btc_betas(
            candles_by_coin,
            coins,
            now_ms=now_ms,
            beta_lookback_hours=beta_lookback_hours,
        )
        for coin, beta_val in betas.items():
            self.update(
                coin,
                ts_ms=now_ms,
                rolling_beta_btc=float(beta_val),
                source="rolling_ols_btc",
            )
        return betas

    def ingest_ctxs(self, ctxs: Any, *, now_ms: int) -> int:
        """Ingest impact/BBO spread and L2 depth fields from HyperCore ``live_ctxs`` or ``metaAndAssetCtxs``."""
        count = 0
        for raw_sym, ctx, _u_row in _iter_hypercore_ctx_items(ctxs):
            canon = canonicalize_coin(raw_sym)
            if not canon:
                continue
            mark_px = opt_finite_float(ctx.get("mark_px") if "mark_px" in ctx else ctx.get("markPx"))
            imp_bps = _extract_impact_spread_bps(ctx, mark_px=mark_px)
            fields: dict[str, Any] = {
                "ts_ms": now_ms,
                "impact_spread_bps": imp_bps,
                "source": "hypercore_ctxs",
            }
            if "bbo_spread_bps" in ctx or "spread_bps" in ctx:
                fields["bbo_spread_bps"] = opt_finite_float(
                    ctx.get("bbo_spread_bps") if "bbo_spread_bps" in ctx else ctx.get("spread_bps")
                )
            if "top5_depth_usd" in ctx:
                fields["top5_depth_usd"] = opt_finite_float(ctx.get("top5_depth_usd"))
            if "depth_5k_ok" in ctx:
                fields["depth_5k_ok"] = None if ctx.get("depth_5k_ok") is None else bool(ctx.get("depth_5k_ok"))
            if "depth_25k_ok" in ctx:
                fields["depth_25k_ok"] = None if ctx.get("depth_25k_ok") is None else bool(ctx.get("depth_25k_ok"))
            if "l2_slip_5k_bps" in ctx:
                fields["l2_slip_5k_bps"] = opt_finite_float(ctx.get("l2_slip_5k_bps"))
            if "l2_slip_25k_bps" in ctx:
                fields["l2_slip_25k_bps"] = opt_finite_float(ctx.get("l2_slip_25k_bps"))
            self.update(canon, **fields)
            count += 1
        return count

    def ingest_mm_calibration(
        self,
        calibration_doc: Mapping[str, Any],
        *,
        now_ms: int | None = None,
    ) -> int:
        """Ingest ``sigma_1s_bps`` and book spread metrics from ``hl_mm_calibration/calibration.json``."""
        if not isinstance(calibration_doc, Mapping):
            return 0
        nested = calibration_doc.get("by_coin") or calibration_doc.get("calibrations")
        entries: Mapping[str, Any] = nested if isinstance(nested, Mapping) else calibration_doc
        count = 0
        for raw_sym, entry in entries.items():
            if not isinstance(entry, Mapping):
                continue
            canon = canonicalize_coin(str(entry.get("coin") or raw_sym))
            if not canon:
                continue
            sig_1s = opt_finite_float(
                entry.get("empirical_sigma_1s_bps")
                if "empirical_sigma_1s_bps" in entry
                else (
                    entry.get("ewma_sigma_1s_bps")
                    if "ewma_sigma_1s_bps" in entry
                    else entry.get("sigma_1s_bps")
                )
            )
            bbo_sp = opt_finite_float(
                entry.get("median_book_spread_bps")
                if "median_book_spread_bps" in entry
                else entry.get("bbo_spread_bps")
            )
            top5_d = opt_finite_float(
                entry.get("top5_depth_usd")
                if "top5_depth_usd" in entry
                else entry.get("median_top5_depth_usd")
            )
            if sig_1s is None and bbo_sp is None and top5_d is None:
                continue
            eff_ts = (
                int(now_ms)
                if now_ms is not None
                else max(0, as_int(entry.get("observed_at_ms"), 0))
            )
            patch: dict[str, Any] = {"ts_ms": eff_ts, "source": "mm_calibration"}
            if sig_1s is not None:
                patch["sigma_1s_bps"] = sig_1s
            if bbo_sp is not None:
                patch["bbo_spread_bps"] = bbo_sp
            if top5_d is not None:
                patch["top5_depth_usd"] = top5_d
            self.update(canon, **patch)
            count += 1
        return count

    def to_snapshot_dict(self) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "count": len(self._snapshots),
            "factors": {sym: self._snapshots[sym].to_dict() for sym in sorted(self._snapshots)},
        }

    @classmethod
    def from_snapshot_dict(cls, doc: Mapping[str, Any]) -> FactorStore:
        store = cls()
        raw_factors = doc.get("factors")
        if isinstance(raw_factors, Mapping):
            for sym, raw_snap in raw_factors.items():
                if not isinstance(raw_snap, Mapping):
                    continue
                payload = dict(raw_snap)
                if not payload.get("symbol"):
                    payload["symbol"] = sym
                snap = FactorSnapshot.from_dict(payload)
                if snap.symbol:
                    store._snapshots[snap.symbol] = snap
        return store

    def save_json(self, path: Path) -> None:
        write_json_atomic(Path(path), self.to_snapshot_dict())

    @classmethod
    def load_json(cls, path: Path) -> FactorStore:
        p = Path(path)
        if not p.is_file():
            return cls()
        raw = json.loads(p.read_text(encoding="utf-8"))
        if not isinstance(raw, Mapping):
            return cls()
        return cls.from_snapshot_dict(raw)
