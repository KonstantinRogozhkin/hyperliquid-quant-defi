"""Read-only live risk snapshot of the Hyperliquid Testnet execution account.

The ALO executor and the post-trade attribution job each run every 4 hours, so an intra-cycle
drawdown, unmanaged ("orphan") positions on one-sided Testnet books, or a large mark-vs-oracle
dislocation stayed invisible to ``/api/v1/overview``, ``/api/v1/metrics`` and alerting between runs.
This module builds a compact snapshot from public ``info`` endpoints only (no signing, no orders)
that a 15-minute worker job writes to ``hl_testnet_risk/latest.json``.

Thin Testnet books routinely push the exchange mark price far away from the (mainnet-sourced)
oracle, so unrealized PnL is reported on both bases: ``mark`` (what the exchange uses for margin)
and ``oracle`` (closer to the strategy's economic exposure).
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import json
import math
from pathlib import Path
import time
from typing import Any

import httpx

from hl_quant import hl_testnet_executor as ex
from hl_quant.common.num import strict_float


@dataclass(frozen=True, slots=True)
class AssetCtx:
    mark_px: float
    oracle_px: float
    funding_apr_pct: float
    premium_bps: float = 0.0
    day_ntl_vlm_usd: float = 0.0
    open_interest_usd: float = 0.0


def _pos_float(raw: Any) -> float | None:
    try:
        x = float(raw)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) and x > 0 else None


def _finite_float(raw: Any, default: float = 0.0) -> float:
    try:
        x = float(raw)
    except (TypeError, ValueError):
        return default
    return x if math.isfinite(x) else default


def parse_asset_ctxs(payload: Any) -> dict[str, AssetCtx]:
    """Parse a ``metaAndAssetCtxs`` response into ``{coin: AssetCtx}`` (coins without prices are skipped)."""
    if not (isinstance(payload, list) and len(payload) == 2 and isinstance(payload[0], dict)):
        return {}
    meta, ctxs = payload
    out: dict[str, AssetCtx] = {}
    for u, ctx in zip(meta.get("universe") or [], ctxs or [], strict=False):
        if not (isinstance(u, dict) and isinstance(ctx, dict)):
            continue
        coin = str(u.get("name") or "").strip()
        mark = _pos_float(ctx.get("markPx"))
        oracle = _pos_float(ctx.get("oraclePx"))
        if not coin or mark is None or oracle is None:
            continue
        funding = _finite_float(ctx.get("funding"), 0.0)
        premium = _finite_float(ctx.get("premium"), 0.0)
        day_ntl_vlm = max(0.0, _finite_float(ctx.get("dayNtlVlm"), 0.0))
        open_interest = max(0.0, _finite_float(ctx.get("openInterest"), 0.0))
        out[coin] = AssetCtx(
            mark_px=mark,
            oracle_px=oracle,
            funding_apr_pct=funding * 24.0 * 365.0 * 100.0,
            premium_bps=premium * 1e4,
            day_ntl_vlm_usd=day_ntl_vlm,
            open_interest_usd=open_interest * mark,
        )
    return out


def fetch_testnet_asset_ctxs(client: httpx.Client) -> dict[str, AssetCtx]:
    resp = ex._post_testnet_info(client, {"type": "metaAndAssetCtxs"})
    return parse_asset_ctxs(resp.json())


# Public, unauthenticated Mainnet ``/info`` (read-only market data, never an execution endpoint).
MAINNET_INFO_URL = "https://api.hyperliquid.xyz/info"


def fetch_mainnet_asset_ctxs(
    client: httpx.Client, *, max_attempts: int = 3, retry_delay_s: float = 0.5
) -> dict[str, AssetCtx]:
    """Read Mainnet ``metaAndAssetCtxs``: the real 24h volume / open interest of each perp.

    Transport errors, 429 and 5xx are retried. The per-attempt timeout is short because the Testnet
    quotes read before this call go stale after ``RiskLimits.max_stale_feed_sec`` (30 s).
    """
    for attempt in range(1, max_attempts + 1):
        try:
            resp = client.post(MAINNET_INFO_URL, json={"type": "metaAndAssetCtxs"}, timeout=5.0)
            resp.raise_for_status()
            return parse_asset_ctxs(resp.json())
        except httpx.HTTPError as exc:
            status = exc.response.status_code if isinstance(exc, httpx.HTTPStatusError) else None
            if attempt == max_attempts or (status is not None and status < 500 and status != 429):
                raise
            time.sleep(retry_delay_s * attempt)
    raise RuntimeError("unreachable: max_attempts must be positive")


def overlay_mainnet_liquidity(
    testnet_ctxs: dict[str, AssetCtx],
    mainnet_ctxs: dict[str, AssetCtx],
) -> dict[str, AssetCtx]:
    """Swap Testnet 24h volume / OI for the Mainnet values of the same coin.

    Testnet volume and OI are a few hundred thousand dollars even for BTC, so the
    $50M / $15M entry floors (sized for real markets) blocked every coin and the ALO
    executor placed no order from 2026-12-01. Volume and OI only say whether the asset
    itself is liquid, so they come from Mainnet. Mark, oracle, premium and funding stay
    Testnet: that is the book the orders hit. A coin absent on Mainnet gets 0 volume / OI
    and stays blocked (fail-closed).
    """
    out: dict[str, AssetCtx] = {}
    for coin, ctx in testnet_ctxs.items():
        main = mainnet_ctxs.get(coin)
        out[coin] = replace(
            ctx,
            day_ntl_vlm_usd=main.day_ntl_vlm_usd if main is not None else 0.0,
            open_interest_usd=main.open_interest_usd if main is not None else 0.0,
        )
    return out


def fetch_book_sides(
    client: httpx.Client,
    coins: list[str],
    *,
    open_orders: list[dict[str, Any]] | None = None,
) -> dict[str, str]:
    """Return ``{coin: "two_sided" | "bid_only" | "ask_only" | "empty" | "unknown"}`` from Testnet ``l2Book``."""
    out: dict[str, str] = {}
    for coin in sorted(set(coins)):
        try:
            resp = ex._post_testnet_info(client, {"type": "l2Book", "coin": coin})
            levels = (resp.json() or {}).get("levels")
        except (httpx.HTTPError, ValueError, AttributeError):
            out[coin] = "unknown"
            continue
        if not (isinstance(levels, list) and len(levels) == 2):
            out[coin] = "unknown"
            continue
        eff_levels = ex.strip_own_orders_from_l2_levels(levels, open_orders, coin) if open_orders else levels
        has_bid, has_ask = bool(eff_levels[0]), bool(eff_levels[1])
        out[coin] = (
            "two_sided" if has_bid and has_ask else "bid_only" if has_bid else "ask_only" if has_ask else "empty"
        )
    return out


def oracle_adjusted_equity_usd(account: ex.AccountSnapshot, asset_ctxs: dict[str, AssetCtx]) -> float:
    """Cap account equity at oracle-repriced equity so thin-book mark spikes cannot inflate HWM."""
    equity = float(account.equity_usd)
    if not asset_ctxs or not math.isfinite(equity):
        return equity
    upnl_mark = 0.0
    upnl_oracle = 0.0
    for coin, raw_szi in account.positions_sz.items():
        szi = float(raw_szi or 0.0)
        if abs(szi) <= 1e-12:
            continue
        u_mark = float(account.position_unrealized_pnl_usd.get(coin, 0.0) or 0.0)
        entry = account.position_entry_px.get(coin)
        ctx = asset_ctxs.get(coin)
        oracle_px = ctx.oracle_px if ctx else None
        u_oracle = szi * (oracle_px - entry) if (oracle_px and entry) else u_mark
        upnl_mark += u_mark
        upnl_oracle += u_oracle
    return min(equity, equity - max(0.0, upnl_mark - upnl_oracle))


def build_risk_snapshot(
    account: ex.AccountSnapshot,
    *,
    high_water_mark_usd: float,
    asset_ctxs: dict[str, AssetCtx],
    book_sides: dict[str, str],
    max_drawdown_pct: float = ex.RiskLimits().max_drawdown_pct,
    target_weights: dict[str, float] | None = None,
    foreign_coins: set[str] | None = None,
    min_orphan_alert_usd: float = 10.0,
    min_perps_equity_usd: float = ex.DEFAULT_MIN_PERPS_EQUITY_USD,
    now_ms: int | None = None,
) -> dict[str, Any]:
    """Pure function: combine an account snapshot, HWM, asset contexts and book sides into a risk record.

    A position is an orphan when its Testnet book is not two-sided: the ALO planner cannot price,
    rebalance or close it, matching ``execute_rebalance_cycle``'s ``coin not in bbo`` rule.
    ``unmanaged_orphan_positions`` counts non-dust orphans that are not retained same-side target
    holdings, not MM-owned ``foreign_coins``, and do not already have a resting reduce-only unwind
    order working on the book.
    """
    equity = float(account.equity_usd)
    oracle_eq = oracle_adjusted_equity_usd(account, asset_ctxs)
    hwm = max(float(high_water_mark_usd or 0.0), oracle_eq if math.isfinite(oracle_eq) else 0.0)
    dd = ex.drawdown_pct(oracle_eq, hwm)
    foreign = set(foreign_coins or ())

    unwind_sz_by_coin: dict[str, float] = {}
    for oo in account.open_orders:
        if not isinstance(oo, dict) or oo.get("isTrigger") is True:
            continue
        c_oo = str(oo.get("coin") or "")
        if not c_oo:
            continue
        szi_oo = float(account.positions_sz.get(c_oo, 0.0) or 0.0)
        if abs(szi_oo) <= 1e-12:
            continue
        oo_side = str(oo.get("side") or "").upper()
        closes_dir = (szi_oo > 0 and oo_side in {"A", "S", "SELL"}) or (szi_oo < 0 and oo_side in {"B", "BUY"})
        has_explicit_sz = ("sz" in oo and oo["sz"] is not None) or ("origSz" in oo and oo["origSz"] is not None)
        if has_explicit_sz:
            raw_sz_val = oo["sz"] if oo.get("sz") is not None else oo.get("origSz")
            oo_sz = abs(float(raw_sz_val or 0.0))
        else:
            oo_sz = abs(szi_oo) if oo.get("reduceOnly") is True else 0.0
        if "reduceOnly" in oo and oo["reduceOnly"] is not None:
            is_reduce_only = bool(oo["reduceOnly"])
        else:
            is_reduce_only = 0.0 < oo_sz <= abs(szi_oo) * 1.001
        if closes_dir and is_reduce_only and oo_sz > 0.0:
            unwind_sz_by_coin[c_oo] = unwind_sz_by_coin.get(c_oo, 0.0) + oo_sz
    resting_unwind_coins = {
        c_oo
        for c_oo, tot_u_sz in unwind_sz_by_coin.items()
        if tot_u_sz >= 0.5 * abs(float(account.positions_sz.get(c_oo, 0.0) or 0.0))
    }

    per_coin: list[dict[str, Any]] = []
    gross = 0.0
    upnl_mark = 0.0
    upnl_oracle = 0.0
    orphan_notional = 0.0
    orphan_upnl = 0.0
    orphans: dict[str, dict[str, Any]] = {}
    unmanaged_orphans = 0
    unknown_books = 0
    max_dev_pct = 0.0
    max_dev_coin = ""
    for coin in sorted(account.positions_sz):
        szi = float(account.positions_sz[coin])
        if abs(szi) <= 1e-12:
            continue
        notional = float(account.position_notional_usd.get(coin, 0.0) or 0.0)
        entry = account.position_entry_px.get(coin)
        u_mark = float(account.position_unrealized_pnl_usd.get(coin, 0.0) or 0.0)
        ctx = asset_ctxs.get(coin)
        mark_px = ctx.mark_px if ctx else (abs(notional / szi) if notional else None)
        oracle_px = ctx.oracle_px if ctx else None
        # Re-price at the oracle when both entry and oracle are known; otherwise fall back to mark.
        u_oracle = szi * (oracle_px - entry) if (oracle_px and entry) else u_mark
        dev_pct = ((mark_px / oracle_px) - 1.0) * 100.0 if (mark_px and oracle_px) else 0.0
        book = book_sides.get(coin, "unknown")
        if book == "unknown":
            unknown_books += 1
        is_orphan = book in {"empty", "bid_only", "ask_only"}

        gross += abs(notional)
        upnl_mark += u_mark
        upnl_oracle += u_oracle
        if abs(dev_pct) > abs(max_dev_pct):
            max_dev_pct, max_dev_coin = dev_pct, coin
        if is_orphan:
            orphan_notional += abs(notional)
            orphan_upnl += u_mark
            tgt_w = float((target_weights or {}).get(coin, 0.0) or 0.0)
            max_retained_ntl = max(float(min_orphan_alert_usd), 2.5 * abs(tgt_w) * max(equity, 1.0))
            retained_target = (
                target_weights is not None
                and (tgt_w * szi > 0.0)
                and abs(notional) <= max_retained_ntl
            )
            has_unwind_order = coin in resting_unwind_coins
            is_unmanaged = (
                abs(notional) >= float(min_orphan_alert_usd)
                and not retained_target
                and not has_unwind_order
                and coin not in foreign
            )
            if is_unmanaged:
                unmanaged_orphans += 1
            orphans[coin] = {
                "szi": szi,
                "notional_usd": round(notional, 4),
                "unrealized_pnl_usd": round(u_mark, 4),
                "book": book,
                "unmanaged": is_unmanaged,
            }
        per_coin.append(
            {
                "coin": coin,
                "szi": szi,
                "notional_usd": round(notional, 4),
                "entry_px": entry,
                "mark_px": mark_px,
                "oracle_px": oracle_px,
                "mark_oracle_dev_pct": round(dev_pct, 4),
                "unrealized_pnl_mark_usd": round(u_mark, 4),
                "unrealized_pnl_oracle_usd": round(u_oracle, 4),
                "funding_apr_pct": round(ctx.funding_apr_pct, 4) if ctx else None,
                "book": book,
                "orphan": is_orphan,
            }
        )

    eq_pos = equity if math.isfinite(equity) and equity > 0 else 0.0
    perp_eq_raw = ex.effective_perp_equity_usd(account)
    perp_eq_pos = perp_eq_raw if math.isfinite(perp_eq_raw) and perp_eq_raw > 0 else eq_pos
    collateral_diag = ex.diagnose_spot_to_perp_collateral(account, min_perps_equity_usd=min_perps_equity_usd)
    gap = upnl_mark - upnl_oracle
    return {
        "observed_at_ms": int(now_ms if now_ms is not None else time.time() * 1000),
        "equity_usd": round(equity, 6),
        "perps_equity_usd": collateral_diag["perps_equity_usd"],
        "spot_usdc_usd": collateral_diag["spot_usdc_usd"],
        "available_spot_usdc_usd": collateral_diag["available_spot_usdc_usd"],
        "spot_to_perp_transfer_needed": collateral_diag["spot_to_perp_transfer_needed"],
        "recommended_spot_to_perp_transfer_usd": collateral_diag["recommended_transfer_usd"],
        "oracle_adjusted_equity_usd": round(oracle_eq, 6) if math.isfinite(oracle_eq) else round(equity, 6),
        "free_margin_usd": round(float(account.free_margin_usd), 6),
        "high_water_mark_usd": round(hwm, 6),
        "drawdown_pct": round(dd, 4),
        "kill_switch_drawdown_pct": float(max_drawdown_pct),
        "drawdown_headroom_pct": round(max(0.0, float(max_drawdown_pct) - dd), 4),
        "open_positions": len(per_coin),
        "gross_notional_usd": round(gross, 4),
        "gross_leverage": round(gross / perp_eq_pos, 6) if perp_eq_pos else None,
        "unrealized_pnl_mark_usd": round(upnl_mark, 4),
        "unrealized_pnl_oracle_usd": round(upnl_oracle, 4),
        "mark_oracle_pnl_gap_usd": round(gap, 4),
        "mark_oracle_pnl_gap_pct": round(abs(gap) / eq_pos * 100.0, 4) if eq_pos else None,
        "max_mark_oracle_dev_pct": round(max_dev_pct, 4),
        "max_mark_oracle_dev_coin": max_dev_coin,
        "orphan_positions": orphans,
        "unmanaged_orphan_positions": unmanaged_orphans,
        "orphan_notional_usd": round(orphan_notional, 4),
        "orphan_unrealized_pnl_usd": round(orphan_upnl, 4),
        "unknown_books": unknown_books,
        "open_orders": len(account.open_orders),
        "per_coin": per_coin,
    }


def capital_floor_fields(
    equity_usd: float,
    capital_base_usd: float | None,
    *,
    max_capital_loss_pct: float = ex.RiskLimits().max_capital_loss_pct,
    capital_floor_base_usd: float | None = None,
) -> dict[str, float]:
    """Cumulative loss and headroom to the executor ``capital_floor`` gate.

    ``capital_base_usd`` is the net external capital (reported as is); the loss is measured
    against the unit-NAV ``capital_floor_base_usd`` when given, else against ``capital_base_usd``.
    Empty when the base is unknown (ledger unreadable and no stored baseline).
    """
    floor_base = capital_floor_base_usd if capital_floor_base_usd is not None else capital_base_usd
    loss = ex.capital_loss_pct(equity_usd, floor_base)
    if loss is None:
        return {}
    out = {
        "capital_base_usd": round(float(capital_base_usd if capital_base_usd is not None else floor_base or 0.0), 6),
        "capital_floor_base_usd": round(float(floor_base or 0.0), 6),
        "capital_loss_pct": round(loss, 4),
        "capital_floor_loss_pct": float(max_capital_loss_pct),
    }
    if max_capital_loss_pct > 0:
        out["capital_floor_headroom_pct"] = round(max(0.0, float(max_capital_loss_pct) - loss), 4)
    return out


def max_audit_drawdown_pct(audit_log_path: Path | None) -> float:
    """Largest ``drawdown_pct`` the executor ever logged on a live (non dry-run) cycle (0.0 if none)."""
    if audit_log_path is None or not audit_log_path.is_file():
        return 0.0
    best = 0.0
    try:
        lines = audit_log_path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return 0.0
    for line in lines:
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
            if not isinstance(rec, dict) or rec.get("mode") == "dry_run":
                continue
            val = strict_float(rec.get("drawdown_pct"))
        except (ValueError, TypeError):
            continue
        if math.isfinite(val):
            best = max(best, val)
    return best


def load_drawdown_tracker(path: Path) -> dict[str, Any] | None:
    """Read the probe-owned all-time drawdown tracker (``None`` when absent or unreadable)."""
    if not path.is_file():
        return None
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(raw, dict):
        return None
    try:
        peak = strict_float(raw.get("peak_equity_usd"))
    except (TypeError, ValueError):
        return None
    if not (math.isfinite(peak) and peak > 0):
        return None
    return raw


def _opt_finite(raw: Any) -> float | None:
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return None
    return val if math.isfinite(val) else None


def update_drawdown_tracker(
    path: Path,
    *,
    equity_usd: float,
    cur_net_flow_usd: float | None,
    seed_peak_usd: float = 0.0,
    seed_max_drawdown_pct: float = 0.0,
    now_ms: int | None = None,
    persist: bool = True,
) -> dict[str, float]:
    """Track the all-time flow-adjusted peak equity and the true maximum drawdown.

    The executor's HWM is re-anchored after a drawdown flatten + cooldown (so trading can resume),
    which makes "drawdown below HWM" useless as a *historical* maximum. This tracker keeps its own
    peak that is only shifted by external deposits/withdrawals (same rules as the HWM, with its own
    flow baseline) and never re-anchored. ``seed_*`` initialise a missing tracker, e.g. from the
    pre-re-anchor HWM and the largest drawdown in the executor audit log.

    While flow tracking is active but the ledger is unreadable (``cur_net_flow_usd is None``), an
    unseen withdrawal would read as a drawdown, so nothing is ratcheted or persisted that cycle.
    """
    prev = load_drawdown_tracker(path)
    if prev is not None:
        peak = float(prev["peak_equity_usd"])
        max_dd = max(0.0, _opt_finite(prev.get("max_drawdown_pct")) or 0.0)
        base_flow = _opt_finite(prev.get("net_external_flow_usd"))
        peak = ex.flow_adjusted_high_water_mark(
            peak,
            base_flow if base_flow is not None else cur_net_flow_usd,
            cur_net_flow_usd,
            current_equity_usd=equity_usd,
            pre_flow_equity_usd=_opt_finite(prev.get("last_equity_usd")),
        )
    else:
        peak = max(0.0, _opt_finite(seed_peak_usd) or 0.0)
        max_dd = max(0.0, _opt_finite(seed_max_drawdown_pct) or 0.0)
        base_flow = None
    flows_ok = ex.hwm_persist_allowed(cur_net_flow_usd, base_flow)
    eq_ok = math.isfinite(equity_usd) and equity_usd > 0
    if eq_ok and flows_ok:
        peak = max(peak, float(equity_usd))
    dd = ex.drawdown_pct(float(equity_usd), peak) if (eq_ok and peak > 0) else 0.0
    if flows_ok:
        max_dd = max(max_dd, dd)
    if persist and eq_ok and flows_ok and peak > 0:
        payload: dict[str, Any] = {
            "peak_equity_usd": float(peak),
            "max_drawdown_pct": float(max_dd),
            "last_equity_usd": float(equity_usd),
            "updated_at_ms": int(now_ms if now_ms is not None else time.time() * 1000),
        }
        if cur_net_flow_usd is not None and math.isfinite(cur_net_flow_usd):
            payload["net_external_flow_usd"] = float(cur_net_flow_usd)
        ex._atomic_write_json(path, payload)
    return {
        "peak_equity_usd": round(peak, 6),
        "drawdown_from_peak_pct": round(dd, 4),
        "max_drawdown_pct": round(max_dd, 4),
    }


CAPITAL_FLOOR_STATE_NAME = "hl_testnet_capital_floor.json"


def _audit_capital_points(audit_log_path: Path | None) -> list[tuple[float, float]]:
    """``(net_external_flow_usd, equity_usd)`` of live executor audit records, oldest first."""
    if audit_log_path is None or not audit_log_path.is_file():
        return []
    try:
        lines = audit_log_path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return []
    out: list[tuple[float, float]] = []
    for line in lines:
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except ValueError:
            continue
        if not isinstance(rec, dict) or rec.get("mode") == "dry_run":
            continue
        flow = _opt_finite(rec.get("capital_base_usd"))
        eq = _opt_finite(rec.get("equity_usd"))
        if flow is None or eq is None or flow <= 0 or eq <= 0:
            continue
        out.append((flow, eq))
    return out


def replay_capital_floor_base(audit_log_path: Path | None) -> dict[str, float] | None:
    """Rebuild the unit-NAV capital-floor base from the executor audit trail.

    The first live record anchors the base at its net external capital (units bought at NAV 1);
    every later change of net capital buys or redeems units at the equity of the record before it.
    ``None`` when the audit log has no usable record.
    """
    pts = _audit_capital_points(audit_log_path)
    if not pts:
        return None
    base, prev_flow = pts[0][0], pts[0][0]
    prev_eq = pts[0][1]
    for flow, eq in pts[1:]:
        base = ex.unit_nav_capital_base(base, prev_flow, flow, pre_flow_equity_usd=prev_eq, current_equity_usd=eq)
        prev_flow, prev_eq = flow, eq
    if not (math.isfinite(base) and base > 0):
        return None
    return {"capital_floor_base_usd": base, "net_external_flow_usd": prev_flow, "last_equity_usd": prev_eq}


def load_capital_floor_state(path: Path) -> dict[str, float] | None:
    """Read the persisted unit-NAV capital-floor base (``None`` when absent or unreadable)."""
    if not path.is_file():
        return None
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(raw, dict):
        return None
    base = _opt_finite(raw.get("capital_floor_base_usd"))
    flow = _opt_finite(raw.get("net_external_flow_usd"))
    if base is None or base <= 0 or flow is None:
        return None
    out = {"capital_floor_base_usd": base, "net_external_flow_usd": flow}
    last_eq = _opt_finite(raw.get("last_equity_usd"))
    if last_eq is not None and last_eq > 0:
        out["last_equity_usd"] = last_eq
    return out


def resolve_capital_floor_base(
    path: Path,
    *,
    equity_usd: float,
    cur_net_flow_usd: float | None,
    audit_log_path: Path | None = None,
    now_ms: int | None = None,
    persist: bool = True,
) -> float | None:
    """Unit-NAV base the ``capital_floor`` gate measures cumulative loss against.

    The stored base (or, the first time, one replayed from the executor audit log, else the
    current net external capital) is carried across any flow since it was stored by
    :func:`ex.unit_nav_capital_base`, using the equity recorded before that flow. A withdrawal to
    another wallet therefore leaves the loss percentage unchanged instead of inflating it.

    While the ledger is unreadable (``cur_net_flow_usd is None``) an unseen flow cannot be
    priced, so the stored base is returned unchanged and nothing is persisted. ``None`` when no
    base is known at all; callers then fall back to the net external capital.
    """
    state = load_capital_floor_state(path)
    if state is None:
        state = replay_capital_floor_base(audit_log_path)
    if state is None:
        if cur_net_flow_usd is None or not math.isfinite(cur_net_flow_usd) or cur_net_flow_usd <= 0:
            return None
        state = {"capital_floor_base_usd": float(cur_net_flow_usd), "net_external_flow_usd": float(cur_net_flow_usd)}
    base = ex.unit_nav_capital_base(
        state["capital_floor_base_usd"],
        state["net_external_flow_usd"],
        cur_net_flow_usd,
        pre_flow_equity_usd=state.get("last_equity_usd"),
        current_equity_usd=equity_usd,
    )
    if not (math.isfinite(base) and base > 0):
        return None
    eq_ok = math.isfinite(equity_usd) and equity_usd > 0
    if persist and eq_ok and cur_net_flow_usd is not None and math.isfinite(cur_net_flow_usd):
        ex._atomic_write_json(
            path,
            {
                "capital_floor_base_usd": float(base),
                "net_external_flow_usd": float(cur_net_flow_usd),
                "last_equity_usd": float(equity_usd),
                "updated_at_ms": int(now_ms if now_ms is not None else time.time() * 1000),
            },
        )
    return float(base)
