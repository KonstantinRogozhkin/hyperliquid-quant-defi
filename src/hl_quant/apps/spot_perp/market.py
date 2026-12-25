from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import httpx

from hl_quant.common.env import env_bool, market_data_bus_enabled, spot_perp_allow_baseline_carry
from hl_quant import hl_boros_fixed_funding as boros
from hl_quant import hl_hyperevm_defi as evm
from hl_quant.alpha.forward_paper.market_feeds import LST_CACHE_NAME
from hl_quant.common.degradation import note_degraded
from hl_quant.alpha.carry.spot_perp.models import (
    HL_INFO_URL,
    PROXY_HEDGE_PAIRS,
    SPOT_TO_PERP_ALIASES,
    SpotPerpPaperConfig,
)
from hl_quant.common.num import as_float
from hl_quant.data.market_data_bus import extract_mids_and_ctxs_from_bus, load_fresh_bus_snapshot
from hl_quant.hl_payback import compute_tier0_lending_apr_from_snapshots


def _load_yield_benchmarks(
    data_root: Path | None,
    cfg: SpotPerpPaperConfig,
) -> tuple[float, float, dict[str, Any]]:
    """Load ``(tier0_apr_pct, yield_stack_apr_pct, ys_inputs)`` once per tick from local snapshots."""
    tier0_apr = float(cfg.tier0_lending_apr_pct)
    ys_apr = float(cfg.default_yield_stack_apr_pct)
    ys_inputs: dict[str, Any] = {}
    if data_root is None:
        return tier0_apr, ys_apr, ys_inputs
    ys_path = data_root / "hl_hyperevm_yield_stack" / "snapshot.json"
    ys_doc: dict[str, Any] | None = None
    if ys_path.is_file():
        try:
            raw = json.loads(ys_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                ys_doc = raw
        except Exception:
            ys_doc = None
    evm_path = data_root / "hl_hyperevm_defi" / "snapshot.json"
    evm_doc: dict[str, Any] | None = None
    if evm_path.is_file():
        try:
            raw_evm = json.loads(evm_path.read_text(encoding="utf-8"))
            if isinstance(raw_evm, dict):
                evm_doc = raw_evm
        except Exception:
            evm_doc = None
    resolved_t0 = compute_tier0_lending_apr_from_snapshots(
        ys_doc,
        evm_doc,
        default_tier0_apr_pct=float(cfg.tier0_lending_apr_pct),
    )
    if resolved_t0 is not None:
        tier0_apr = resolved_t0
    if isinstance(ys_doc, dict):
        from hl_quant.hl_hyperevm_yield_stack import is_allocatable_yield_stack_strategy

        raw_in = ys_doc.get("inputs")
        if isinstance(raw_in, dict):
            ys_inputs = dict(raw_in)

        evm_chain = evm_doc["chain"] if isinstance(evm_doc, dict) and isinstance(evm_doc.get("chain"), dict) else evm_doc or {}
        if abs(as_float(evm_chain.get("usdt0_peg_discount_bps"), 0.0)) <= 50.0:
            strat_cands = [
                as_float(s.get("net_deposit_apr_pct"))
                for s in (ys_doc.get("strategies") or [])
                if isinstance(s, dict)
                and is_allocatable_yield_stack_strategy(s)
                and as_float(s.get("net_deposit_apr_pct"), 0.0) > 0.0
                and (s.get("liq_buffer_pct") is None or as_float(s.get("liq_buffer_pct"), 0.0) >= 20.0)
            ]
            if strat_cands:
                ys_apr = max(ys_apr, max(strat_cands))
    lst_cache_path = data_root / "hl_forward_paper" / LST_CACHE_NAME
    if lst_cache_path.is_file():
        try:
            lst_doc = json.loads(lst_cache_path.read_text(encoding="utf-8"))
            apy_map = lst_doc.get("apy") if isinstance(lst_doc, dict) else None
            if isinstance(apy_map, dict):
                eth_apy = as_float(apy_map.get("ETH"), 0.0)
                sol_apy = as_float(apy_map.get("SOL"), 0.0)
                if 0.0 < eth_apy <= 0.30:
                    ys_inputs.setdefault("wbeth_apy_pct", round(eth_apy * 100.0, 4))
                if 0.0 < sol_apy <= 0.30:
                    ys_inputs.setdefault("bnsol_apy_pct", round(sol_apy * 100.0, 4))
        except (OSError, ValueError, TypeError) as exc:
            note_degraded(__name__, "read_lst_yields_cache", exc)
    if tier0_apr == float(cfg.tier0_lending_apr_pct):
        for fb_rel in (
            ("hl_autopilot", "state.json"),
            ("hl_frontier_history", "latest_summary.json"),
        ):
            fb_path = data_root / fb_rel[0] / fb_rel[1]
            if fb_path.is_file():
                try:
                    fb_doc = json.loads(fb_path.read_text(encoding="utf-8"))
                    if isinstance(fb_doc, dict):
                        rt_doc = fb_doc["risk_telemetry"] if isinstance(fb_doc.get("risk_telemetry"), dict) else fb_doc
                        fb_t0 = as_float(rt_doc.get("tier0_lending_apr_pct"), 0.0)
                        if fb_t0 > 0.0:
                            tier0_apr = min(25.0, fb_t0)
                            break
                except Exception:
                    pass
    return tier0_apr, ys_apr, ys_inputs


def _resolve_khype_loop_rates(
    ys_inputs: dict[str, Any],
    cfg: SpotPerpPaperConfig,
    data_root: Path | None = None,
) -> tuple[float, float]:
    """Resolve live ``(khype_staking_apr_pct, hyperlend_borrow_apr_pct)`` from HyperEVM snapshots with safe defaults."""
    staking_apr = as_float(ys_inputs.get("khype_apy_pct"), 0.0)
    if staking_apr <= 0.0:
        staking_apr = as_float(ys_inputs.get("sthype_apy_pct"), 0.0)
    borrow_apr = 0.0
    for key in (
        "hyperlend_borrow_apr_pct",
        "hyperlend_usdc_borrow_apr_pct",
        "felix_borrow_apr_pct",
        "felix_feusd_borrow_apr_pct",
        "stable_borrow_apr_pct",
    ):
        val = as_float(ys_inputs.get(key), 0.0)
        if val > 0.0:
            borrow_apr = val
            break

    if (staking_apr <= 0.0 or borrow_apr <= 0.0) and data_root is not None:
        for rel in (
            "hl_hyperevm_defi/snapshot.json",
            "paper/hl_hyperevm_defi/snapshot.json",
            "hl_hyperevm_yield_stack/snapshot.json",
            "paper/hl_hyperevm_yield_stack/snapshot.json",
        ):
            p = data_root / rel
            if not p.is_file():
                continue
            try:
                doc = json.loads(p.read_text(encoding="utf-8"))
            except Exception:
                continue
            if not isinstance(doc, dict):
                continue
            inp = doc["inputs"] if isinstance(doc.get("inputs"), dict) else doc
            if staking_apr <= 0.0:
                for sk in ("khype_apy_pct", "khype_staking_apr_pct", "sthype_apy_pct"):
                    sv = as_float(inp.get(sk), as_float(doc.get(sk), 0.0))
                    if sv > 0.0:
                        staking_apr = sv
                        break
            if borrow_apr <= 0.0:
                for bk in (
                    "hyperlend_borrow_apr_pct",
                    "hyperlend_usdc_borrow_apr_pct",
                    "felix_borrow_apr_pct",
                    "felix_feusd_borrow_apr_pct",
                    "stable_borrow_apr_pct",
                ):
                    bv = as_float(inp.get(bk), as_float(doc.get(bk), 0.0))
                    if bv > 0.0:
                        borrow_apr = bv
                        break
            if staking_apr > 0.0 and borrow_apr > 0.0:
                break

    if staking_apr <= 0.0:
        staking_apr = max(float(cfg.default_khype_staking_apr_pct), float(cfg.default_lst_collateral_apr_pct))
    if borrow_apr <= 0.0:
        borrow_apr = float(cfg.default_khype_borrow_apr_pct)
    return round(min(20.0, max(0.0, staking_apr)), 3), round(min(25.0, max(0.0, borrow_apr)), 3)


def _compute_spot_leg_rt_slip_bps(
    sb: list[tuple[float, float]],
    sa: list[tuple[float, float]],
    clip_usd: float,
) -> float | None:
    """Measure round-trip VWAP slippage (bps) on the spot L2 book alone for ``clip_usd``."""
    if not isinstance(sb, (list, tuple)) or not isinstance(sa, (list, tuple)) or not sb or not sa or clip_usd <= 0.0:
        return None
    if not isinstance(sb[0], (list, tuple)) or len(sb[0]) < 2 or not isinstance(sa[0], (list, tuple)) or len(sa[0]) < 2:
        return None
    best_bid = as_float(sb[0][0])
    best_ask = as_float(sa[0][0])
    if best_bid <= 0.0 or best_ask <= 0.0 or best_ask < best_bid:
        return None
    mid = 0.5 * (best_bid + best_ask)

    def _vwap(levels: list[tuple[float, float]]) -> float | None:
        rem = clip_usd
        qty_tot = 0.0
        usd_tot = 0.0
        for lvl in levels:
            if not isinstance(lvl, (list, tuple)) or len(lvl) < 2:
                continue
            px = as_float(lvl[0])
            sz = as_float(lvl[1])
            if px <= 0.0 or sz <= 0.0:
                continue
            lvl_usd = px * sz
            take_usd = min(rem, lvl_usd)
            qty_tot += take_usd / px
            usd_tot += take_usd
            rem -= take_usd
            if rem <= 1e-6:
                break
        if rem > 1e-2 or qty_tot <= 0.0:
            return None
        return usd_tot / qty_tot

    buy_vwap = _vwap(sa)
    sell_vwap = _vwap(sb)
    if buy_vwap is None or sell_vwap is None:
        return None
    buy_slip = max(0.0, (buy_vwap - mid) / mid * 1e4)
    sell_slip = max(0.0, (mid - sell_vwap) / mid * 1e4)
    return round(buy_slip + sell_slip, 3)


def _split_raw_l2_book(raw_book: Any) -> tuple[Any, Any]:
    if isinstance(raw_book, (tuple, list)) and len(raw_book) == 2:
        return raw_book[0], raw_book[1]
    return [], []


def load_local_boros_fixed_rates(
    data_root: Path | None,
    *,
    now_ms: int | None = None,
    max_snapshot_age_ms: int = 24 * 3_600_000,
) -> dict[str, dict[str, Any]]:
    """Load actionable, non-stale Hyperliquid fixed-rate bids from local ``hl_boros/snapshot.json``."""
    if data_root is None:
        return {}
    snap_path = data_root / "hl_boros" / "snapshot.json"
    if not snap_path.is_file():
        return {}
    try:
        doc = json.loads(snap_path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    if not isinstance(doc, dict):
        return {}
    ref_ms = int(now_ms if now_ms is not None else time.time() * 1000)
    obs_ms = int(as_float(doc.get("observed_at_ms"), 0.0))
    if obs_ms > 0 and max_snapshot_age_ms > 0 and (ref_ms - obs_ms) > max_snapshot_age_ms:
        return {}
    markets = doc.get("markets")
    if not isinstance(markets, list):
        return {}
    out: dict[str, dict[str, Any]] = {}
    for m in markets:
        if not isinstance(m, dict):
            continue
        if not m.get("is_hyperliquid") or m.get("is_spread_market") or not m.get("is_actionable", True):
            continue
        raw_mat = as_float(m.get("maturity_ts", m.get("maturity_ms")), 0.0)
        if raw_mat > 0.0:
            mat_ms = int(raw_mat * 1000.0) if raw_mat < 1e12 else int(raw_mat)
            days = (mat_ms - ref_ms) / 86_400_000.0
        else:
            days = as_float(m.get("days_to_maturity"), 0.0)
            mat_ms = (obs_ms if obs_ms > 0 else ref_ms) + int(days * 86_400_000.0)
            days = (mat_ms - ref_ms) / 86_400_000.0
        bid = m.get("best_bid_apr_pct")
        if days < 7.0 or bid is None:
            continue
        u = str(m.get("underlying") or "").upper()
        bid_f = float(bid)
        if not u:
            continue
        if u not in out or bid_f > float(out[u]["fixed_bid_apr_pct"]):
            out[u] = {
                "fixed_bid_apr_pct": round(bid_f, 2),
                "days_to_maturity": round(days, 2),
                "maturity_ms": mat_ms,
                "market_name": str(m.get("name") or u),
            }
    return out


# --------------------------------------------------------------------------- Live Readers & Scanner


def fetch_hlp_vault_summary(
    client: httpx.Client,
    *,
    vault_address: str = evm.HLP_VAULT_ADDRESS,
    info_url: str = HL_INFO_URL,
) -> tuple[float, float]:
    """Fetch live HLP parent vault ``(apr_pct, tvl_usd)`` with a single lightweight POST."""
    r = client.post(info_url, json={"type": "vaultDetails", "vaultAddress": vault_address})
    r.raise_for_status()
    vd = r.json() or {}
    if not isinstance(vd, dict):
        return 0.0, 0.0
    apr_pct = round(as_float(vd.get("apr")) * 100.0, 2)
    tvl_usd = 0.0
    for p_name, p_data in vd.get("portfolio") or []:
        if p_name == "allTime":
            hist = (p_data or {}).get("accountValueHistory") or []
            if hist:
                tvl_usd = round(as_float(hist[-1][1]), 2)
            break
    return apr_pct, tvl_usd


def fetch_boros_hl_fixed_rates(client: httpx.Client) -> dict[str, float]:
    """Optional lookup of live Pendle Boros fixed-bid APRs (%) by underlying for HL perps."""
    out: dict[str, float] = {}
    try:
        _, mkts = boros.fetch_boros_active_markets(client)
        for m in mkts:
            if not (m.is_hyperliquid and not m.is_spread_market and m.days_to_maturity >= 7.0 and m.is_actionable):
                continue
            if m.best_bid_apr_pct is None:
                continue
            u = m.underlying.upper()
            if u not in out or m.best_bid_apr_pct > out[u]:
                out[u] = round(float(m.best_bid_apr_pct), 2)
    except Exception:
        return {}
    return out


def _bus_enabled() -> bool:
    return market_data_bus_enabled()


def _live_borrow_rates_enabled(
    cfg: SpotPerpPaperConfig,
    *,
    explicit_override: bool | None = None,
) -> bool:
    if explicit_override is not None:
        return bool(explicit_override)
    if cfg.use_live_borrow_rates:
        return True
    return env_bool("HL_USE_LIVE_BORROW_RATES")


def _baseline_floor_carry_enabled(
    cfg: SpotPerpPaperConfig,
    *,
    explicit_override: bool | None = None,
) -> bool:
    if explicit_override is not None:
        return bool(explicit_override)
    if cfg.allow_baseline_floor_carry:
        return True
    return spot_perp_allow_baseline_carry()


def load_perp_contexts_from_bus(
    *,
    bus_snapshot: dict[str, Any] | None = None,
    bus_data_root: Path | None = None,
    max_age_s: float = 30.0,
    now_ms: int | None = None,
) -> tuple[dict[str, dict[str, Any]] | None, dict[str, Any] | None]:
    """Extract HyperCore perp contexts from a fresh shared MarketDataBus snapshot (or ``(None, None)``)."""
    if bus_snapshot is None and bus_data_root is None and not _bus_enabled():
        return None, None
    snap = bus_snapshot
    if snap is None:
        snap = load_fresh_bus_snapshot(bus_data_root, max_age_s=max_age_s, now_ms=now_ms)
        if snap is None and bus_data_root is not None and _bus_enabled():
            snap = load_fresh_bus_snapshot(None, max_age_s=max_age_s, now_ms=now_ms)
    if snap is None:
        return None, None
    mids, ctxs = extract_mids_and_ctxs_from_bus(snap)
    perps: dict[str, dict[str, Any]] = {}
    for coin, ctx in ctxs.items():
        mark = as_float(ctx.get("mark_px"), as_float(mids.get(coin)))
        funding_raw = ctx.get("funding_rate_h", ctx.get("funding"))
        oi_usd_raw = ctx.get("oi_usd")
        day_vol_raw = ctx.get("day_vol_usd")
        if mark <= 0 or funding_raw is None or oi_usd_raw is None or day_vol_raw is None:
            continue
        oi_usd = as_float(oi_usd_raw)
        day_vol = as_float(day_vol_raw)
        if oi_usd <= 0 or day_vol <= 0:
            continue
        oracle = as_float(ctx.get("oracle_px"))
        perps[coin] = {
            "coin": coin,
            "mark_px": mark,
            "oracle_px": oracle if oracle > 0 else mark,
            "funding_rate_h": as_float(funding_raw),
            "day_vol_usd": day_vol,
            "oi_usd": oi_usd,
            "only_isolated": bool(ctx.get("only_isolated", False)),
            "max_leverage": int(ctx.get("max_leverage") or 10),
        }
    if not perps:
        return None, None
    return perps, snap


def fetch_matched_spot_perp_markets(
    client: httpx.Client,
    *,
    info_url: str = HL_INFO_URL,
    min_spot_vol_usd: float = 10_000.0,
    include_bases: set[str] | None = None,
    bus_snapshot: dict[str, Any] | None = None,
    bus_data_root: Path | None = None,
    bus_max_age_s: float = 30.0,
    now_ms: int | None = None,
) -> list[dict[str, Any]]:
    """Fetch HyperCore USDC spot pairs matched cleanly via ``ctx['coin']`` to HyperCore perps.

    Note: ``spotMetaAndAssetCtxs`` universe and ctx lists are NOT index-aligned (ctxs include
    delisted/historical pairs), so matching MUST join on ``ctx['coin'] == u['name']``.
    Currently held ``include_bases`` bypass the ``min_spot_vol_usd`` and ``[0.90, 1.10]`` parity
    filters so depegged or illiquid open positions are accurately marked to market and closed.
    """
    held_bases = set(include_bases or set())
    held_upper = {b.upper() for b in held_bases}
    bus_perps, resolved_snap = load_perp_contexts_from_bus(
        bus_snapshot=bus_snapshot,
        bus_data_root=bus_data_root,
        max_age_s=bus_max_age_s,
        now_ms=now_ms,
    )
    if bus_perps is not None:
        perps = bus_perps
    else:
        p_resp = client.post(info_url, json={"type": "metaAndAssetCtxs"})
        p_resp.raise_for_status()
        p_meta, p_ctxs = p_resp.json()
        perps = {}
        for u, ctx in zip(p_meta.get("universe") or [], p_ctxs or [], strict=False):
            if u.get("isDelisted"):
                continue
            coin = str(u.get("name") or "").strip()
            mark = as_float(ctx.get("markPx"))
            if not coin or mark <= 0:
                continue
            perps[coin] = {
                "coin": coin,
                "mark_px": mark,
                "oracle_px": as_float(ctx.get("oraclePx")) if as_float(ctx.get("oraclePx")) > 0 else mark,
                "funding_rate_h": as_float(ctx.get("funding")),
                "day_vol_usd": as_float(ctx.get("dayNtlVlm")),
                "oi_usd": as_float(ctx.get("openInterest")) * mark,
                "only_isolated": bool(u.get("onlyIsolated", False))
                or str(u.get("marginMode") or "") in {"strictIsolated", "noCross", "onlyIsolated"},
                "max_leverage": int(u.get("maxLeverage") or 10),
            }

    if (
        resolved_snap is not None
        and isinstance(resolved_snap.get("spot_meta_and_ctxs"), list)
        and len(resolved_snap["spot_meta_and_ctxs"]) == 2
    ):
        s_meta, s_ctxs = resolved_snap["spot_meta_and_ctxs"]
    else:
        s_resp = client.post(info_url, json={"type": "spotMetaAndAssetCtxs"})
        s_resp.raise_for_status()
        s_meta, s_ctxs = s_resp.json()
    tokens_by_idx = {int(t["index"]): t for t in (s_meta.get("tokens") or [])}
    univ_by_name = {str(u.get("name")): u for u in (s_meta.get("universe") or [])}

    # Keep the highest-volume USDC spot pair per underlying perp (prefer exact canonical bridge over proxy).
    best_by_perp: dict[str, dict[str, Any]] = {}
    for ctx in s_ctxs or []:
        pair_name = str(ctx.get("coin") or "")
        u = univ_by_name.get(pair_name)
        if not u:
            continue
        toks = u.get("tokens") or []
        if len(toks) < 2:
            continue
        t0 = tokens_by_idx.get(int(toks[0]), {})
        t1 = tokens_by_idx.get(int(toks[1]), {})
        quote = str(t1.get("name") or "").upper()
        if quote != "USDC":
            continue
        spot_tok = str(t0.get("name") or "").strip()
        spot_mid = as_float(ctx.get("midPx")) if as_float(ctx.get("midPx")) > 0 else as_float(ctx.get("markPx"))
        spot_vol = as_float(ctx.get("dayNtlVlm"))
        if not spot_tok or spot_mid <= 0:
            continue

        perp_cand = SPOT_TO_PERP_ALIASES.get(spot_tok, spot_tok)
        if perp_cand not in perps and spot_tok.startswith("U") and spot_tok[1:] in perps:
            perp_cand = spot_tok[1:]
        if perp_cand not in perps:
            continue

        is_held = perp_cand in held_bases or perp_cand.upper() in held_upper
        if not is_held and spot_vol < min_spot_vol_usd:
            continue

        p = perps[perp_cand]
        ratio = spot_mid / p["mark_px"]
        if not is_held and not (0.90 <= ratio <= 1.10):
            continue

        is_proxy = (spot_tok, perp_cand) in PROXY_HEDGE_PAIRS
        row = {
            "base_symbol": perp_cand,
            "spot_pair": pair_name,
            "spot_token": spot_tok,
            "quote_token": quote,
            "is_proxy_hedge": is_proxy,
            "spot_mid_px": spot_mid,
            "spot_day_vol_usd": spot_vol,
            "perp_mark_px": p["mark_px"],
            "perp_oracle_px": p["oracle_px"],
            "funding_rate_h": p["funding_rate_h"],
            "perp_day_vol_usd": p["day_vol_usd"],
            "perp_oi_usd": p["oi_usd"],
            "only_isolated": p["only_isolated"],
            "max_leverage": p["max_leverage"],
        }
        prev = best_by_perp.get(perp_cand)
        if (
            prev is None
            or (prev["is_proxy_hedge"] and not is_proxy)
            or (prev["is_proxy_hedge"] == is_proxy and spot_vol > prev["spot_day_vol_usd"])
        ):
            best_by_perp[perp_cand] = row

    rows = list(best_by_perp.values())
    rows.sort(key=lambda r: (-r["spot_day_vol_usd"], r["base_symbol"]))
    return rows
