"""Live Hyperliquid account snapshot behind SIWE (on-demand, 3-5s TTL cache, zero idle polling).

Moved verbatim from ``hl_quant.live_desk`` (a re-export facade). :class:`LiveDeskService` reads
``clearinghouseState``, ``spotClearinghouseState``, ``frontendOpenOrders``, ``userFills``,
``userVaultEquities``, ``subAccounts`` and ``userAbstraction`` concurrently on Mainnet or Testnet,
with Unified vs Standard account equity deduplication, and inherits the cross-venue arb readers.
Authorization (session + ``can_access_address``) is enforced by the route, see
``hl_quant.api.routers.live``.
"""

from __future__ import annotations

import math
import threading
import time
from typing import Any

from hl_quant.api.live_arb_service import LiveArbService
from hl_quant.api.live_service_base import (
    _USD_STABLES,
    HL_MAINNET_INFO_URL,
    HL_TESTNET_INFO_URL,
    HLP_VAULT_ADDRESS,
    _f,
    _fmt_utc_sec,
    _opt_f,
    cache_ttl_s,
    logger,
)
from hl_quant.api.siwe_auth import normalize_evm_address
from hl_quant.common.io import dict_or_empty


class LiveDeskService(LiveArbService):
    """Thread-safe on-demand fetcher with short TTL caching (zero background polling when idle)."""

    def get_live_account(
        self,
        address: str,
        *,
        network: str = "mainnet",
        force: bool = False,
        now_s: float | None = None,
    ) -> dict[str, Any]:
        """Fetch live Hyperliquid Perp + Spot + Vaults + Open Orders + Recent Fills with 3–5s TTL cache.

        Concurrent cache misses for the same ``(network, address)`` share one upstream fan-out (singleflight).
        """
        norm_addr = normalize_evm_address(address)
        if not norm_addr:
            raise ValueError("Invalid Ethereum address")
        net = (network or "mainnet").strip().lower()
        if net not in {"mainnet", "testnet"}:
            raise ValueError(f"Unsupported network: {network}")
        ttl_s = cache_ttl_s()
        eff_ttl = min(1.5, ttl_s) if force else ttl_s
        cache_key = f"acct:{net}:{norm_addr.lower()}"
        ok, cached, age_s = self._cache_get(cache_key, eff_ttl, time.monotonic())
        if ok and isinstance(cached, dict):
            return {**cached, "cache_hit": True, "cache_age_s": round(age_s, 2), "cache_ttl_s": ttl_s}
        return self._singleflight(
            cache_key,
            lambda: self._fetch_live_account(norm_addr, network=net, force=force, now_s=now_s),
        )

    def _fetch_live_account(
        self,
        address: str,
        *,
        network: str = "mainnet",
        force: bool = False,
        now_s: float | None = None,
    ) -> dict[str, Any]:
        norm_addr = normalize_evm_address(address)
        if not norm_addr:
            raise ValueError("Invalid Ethereum address")
        net = (network or "mainnet").strip().lower()
        if net not in {"mainnet", "testnet"}:
            raise ValueError(f"Unsupported network: {network}")

        ttl_s = cache_ttl_s()
        eff_ttl = min(1.5, ttl_s) if force else ttl_s
        now_mono = time.monotonic()
        cache_key = f"acct:{net}:{norm_addr.lower()}"
        ok, cached, age_s = self._cache_get(cache_key, eff_ttl, now_mono)
        if ok and isinstance(cached, dict):
            return {**cached, "cache_hit": True, "cache_age_s": round(age_s, 2), "cache_ttl_s": ttl_s}

        info_url = HL_MAINNET_INFO_URL if net == "mainnet" else HL_TESTNET_INFO_URL
        wall_now = float(now_s if now_s is not None else time.time())
        degraded_lock = threading.Lock()
        degraded_sections: list[str] = []

        def _mark_degraded(section: str) -> None:
            with degraded_lock:
                if section not in degraded_sections:
                    degraded_sections.append(section)

        def _tracked_info(section: str, payload: dict[str, Any], default: Any) -> Any:
            try:
                return self._post_hl_info(info_url, payload)
            except Exception as exc:
                logger.warning("live_desk section %s failed: %s", section, type(exc).__name__)
                _mark_degraded(section)
                return default

        def _best_effort_info(payload: dict[str, Any], default: Any) -> Any:
            try:
                return self._post_hl_info(info_url, payload)
            except Exception:
                return default

        # clearinghouseState and spotClearinghouseState are both equity-critical (especially on Unified Accounts).
        fut_ch = self._account_pool.submit(self._post_hl_info, info_url, {"type": "clearinghouseState", "user": norm_addr})
        fut_spot = self._account_pool.submit(
            self._post_hl_info, info_url, {"type": "spotClearinghouseState", "user": norm_addr}
        )
        fut_oo = self._account_pool.submit(_tracked_info, "open_orders", {"type": "frontendOpenOrders", "user": norm_addr}, None)
        fut_fills = self._account_pool.submit(_tracked_info, "recent_fills", {"type": "userFills", "user": norm_addr}, None)
        fut_vaults = self._account_pool.submit(_tracked_info, "vaults", {"type": "userVaultEquities", "user": norm_addr}, None)
        fut_subs = self._account_pool.submit(_tracked_info, "subaccounts", {"type": "subAccounts", "user": norm_addr}, None)
        fut_abs = self._account_pool.submit(_best_effort_info, {"type": "userAbstraction", "user": norm_addr}, "")
        fut_meta = self._account_pool.submit(self._get_perp_meta, net, info_url, ttl_s, now_mono)

        ch = fut_ch.result()
        if not isinstance(ch, dict):
            raise RuntimeError("Invalid clearinghouseState response")
        spot_raw = fut_spot.result()
        if not isinstance(spot_raw, dict):
            raise RuntimeError("Invalid spotClearinghouseState response")
        oo_raw = fut_oo.result()
        fills_raw = fut_fills.result()
        vaults_raw = fut_vaults.result()
        subs_raw = fut_subs.result()
        abs_raw = fut_abs.result()
        perp_meta: dict[str, dict[str, float]] = {}
        try:
            perp_meta = fut_meta.result() or {}
        except Exception:
            _mark_degraded("perp_meta")
            perp_meta = {}

        margin = ch.get("marginSummary") or ch.get("crossMarginSummary") or {}
        perps_eq = _f(margin.get("accountValue"))
        used_margin = _f(margin.get("totalMarginUsed"))
        total_ntl_pos = _f(margin.get("totalNtlPos"))
        withdrawable = _f(ch.get("withdrawable"))
        maint_margin = _f(ch.get("crossMaintenanceMarginUsed"))

        # Parse open Perp positions
        positions: list[dict[str, Any]] = []
        total_upnl = 0.0
        gross_ntl_calc = 0.0
        net_delta_usd = 0.0
        for item in ch.get("assetPositions") or []:
            pos = item.get("position") if isinstance(item, dict) else None
            if not isinstance(pos, dict):
                continue
            coin = str(pos.get("coin") or "").strip()
            szi = _f(pos.get("szi"))
            if not coin or abs(szi) <= 1e-12:
                continue
            entry_px = _opt_f(pos.get("entryPx"))
            ctx = perp_meta.get(coin, {})
            mark_px = _opt_f(ctx.get("mark_px"))
            oracle_px = _opt_f(ctx.get("oracle_px"))
            pos_val = abs(_f(pos.get("positionValue")))
            if pos_val <= 0 and mark_px and mark_px > 0:
                pos_val = abs(szi) * mark_px
            elif pos_val <= 0 and entry_px and entry_px > 0:
                pos_val = abs(szi) * entry_px
            if (mark_px is None or mark_px <= 0) and pos_val > 0 and abs(szi) > 0:
                mark_px = pos_val / abs(szi)

            upnl = _f(pos.get("unrealizedPnl"))
            roe_raw = _opt_f(pos.get("returnOnEquity"))
            lev_obj = dict_or_empty(pos.get("leverage"))
            lev_type = str(lev_obj.get("type") or "cross")
            lev_val = _f(lev_obj.get("value"), 1.0)
            cum_fund = dict_or_empty(pos.get("cumFunding"))

            total_upnl += upnl
            gross_ntl_calc += pos_val
            net_delta_usd += math.copysign(pos_val, szi)

            positions.append(
                {
                    "coin": coin,
                    "side": "LONG" if szi > 0 else "SHORT",
                    "szi": szi,
                    "entry_px": entry_px,
                    "mark_px": mark_px,
                    "oracle_px": oracle_px,
                    "liquidation_px": _opt_f(pos.get("liquidationPx")),
                    "position_value_usd": round(pos_val, 2),
                    "margin_used_usd": round(_f(pos.get("marginUsed")), 2),
                    "leverage_type": lev_type,
                    "leverage_value": round(lev_val, 2),
                    "unrealized_pnl_usd": round(upnl, 2),
                    "roe_pct": round(roe_raw * 100.0, 2) if roe_raw is not None else None,
                    "funding_apr_pct": round(_f(ctx.get("funding_apr_pct")), 2) if coin in perp_meta else None,
                    "cum_funding_since_open_usd": round(-_f(cum_fund.get("sinceOpen")), 2),
                    "cum_funding_all_time_usd": round(-_f(cum_fund.get("allTime")), 2),
                }
            )
        positions.sort(key=lambda r: (-abs(float(r["position_value_usd"])), str(r["coin"])))
        effective_gross_ntl = max(total_ntl_pos, gross_ntl_calc)

        # Parse Spot balances + Unified Account deduplication
        raw_balances = spot_raw.get("balances") or []
        has_non_usd_balance = any(
            isinstance(b, dict)
            and str(b.get("coin") or "").strip() not in ("", *_USD_STABLES)
            and _f(b.get("total")) > 1e-12
            for b in raw_balances
        )
        has_non_usd_fill_fee = isinstance(fills_raw, list) and any(
            isinstance(fl, dict)
            and str(fl.get("feeToken") or "USDC").strip().upper() not in ("", *_USD_STABLES)
            and abs(_f(fl.get("fee"))) > 1e-12
            for fl in fills_raw[:25]
        )
        spot_px_map: dict[str, float] = {s: 1.0 for s in _USD_STABLES}
        spot_px_failed = False
        if has_non_usd_balance or has_non_usd_fill_fee:
            try:
                spot_px_map = self._get_spot_px_map(net, info_url, ttl_s, now_mono)
            except Exception:
                _mark_degraded("spot_prices")
                if has_non_usd_balance:
                    spot_px_failed = True

        spot_balances: list[dict[str, Any]] = []
        spot_usdc_total = 0.0
        spot_usdc_hold = 0.0
        non_usdc_spot_usd = 0.0
        unpriced_spot_token = False
        for bal in raw_balances:
            if not isinstance(bal, dict):
                continue
            c_name = str(bal.get("coin") or "").strip()
            tot = _f(bal.get("total"))
            hold = _f(bal.get("hold"))
            if not c_name or tot <= 1e-12:
                continue
            px = 1.0 if c_name.upper() in _USD_STABLES else _f(spot_px_map.get(c_name))
            if px <= 0 and c_name in perp_meta:
                px = _f(perp_meta[c_name].get("mark_px"))
            val_usd = tot * px if px > 0 else None
            if c_name == "USDC":
                spot_usdc_total = tot
                spot_usdc_hold = hold
            elif val_usd is not None:
                non_usdc_spot_usd += val_usd
            else:
                unpriced_spot_token = True
            spot_balances.append(
                {
                    "coin": c_name,
                    "total": tot,
                    "hold": hold,
                    "available": max(0.0, tot - hold),
                    "mid_px_usd": px if px > 0 else None,
                    "value_usd": round(val_usd, 2) if val_usd is not None else None,
                    "entry_ntl_usd": _opt_f(bal.get("entryNtl")),
                }
            )
        spot_balances.sort(key=lambda r: (-(r["value_usd"] or 0.0), str(r["coin"])))

        abstraction = abs_raw.strip() if isinstance(abs_raw, str) else ""
        if abstraction:
            is_unified = abstraction in {"unifiedAccount", "portfolioMargin"}
        else:
            is_unified = withdrawable <= 0.0 and (
                (perps_eq <= 0.0 and (spot_usdc_hold > 0.0 or bool(positions)))
                or (spot_usdc_hold > 0.0 and perps_eq > 0.0 and spot_usdc_hold >= 0.9 * perps_eq)
            )

        # Parse Vaults (incl. HLP)
        vaults_failed = vaults_raw is None
        vaults: list[dict[str, Any]] = []
        vaults_total_usd = 0.0
        if isinstance(vaults_raw, list):
            for v in vaults_raw:
                if not isinstance(v, dict):
                    continue
                v_addr = str(v.get("vaultAddress") or "").strip()
                v_eq = _f(v.get("equity"))
                if not v_addr or v_eq <= 0.005:
                    continue
                vaults_total_usd += v_eq
                is_hlp = v_addr.lower() == HLP_VAULT_ADDRESS
                vaults.append(
                    {
                        "vault_address": v_addr,
                        "name": "HLP Vault" if is_hlp else f"Vault {v_addr[:6]}...{v_addr[-4:]}",
                        "is_hlp": is_hlp,
                        "equity_usd": round(v_eq, 2),
                        "locked_until_ms": int(v["lockedUntilTimestamp"]) if v.get("lockedUntilTimestamp") else None,
                    }
                )

        # Parse Subaccounts
        subaccounts: list[dict[str, Any]] = []
        if isinstance(subs_raw, list):
            for sa in subs_raw:
                if not isinstance(sa, dict):
                    continue
                sa_addr = str(sa.get("subAccountUser") or "").strip()
                sa_ch = dict_or_empty(sa.get("clearinghouseState"))
                sa_ms = dict_or_empty(sa_ch.get("marginSummary"))
                sa_eq = _f(sa_ms.get("accountValue"))
                if sa_addr:
                    subaccounts.append(
                        {
                            "name": str(sa.get("name") or f"Sub {sa_addr[:6]}"),
                            "address": sa_addr,
                            "equity_usd": round(sa_eq, 2),
                        }
                    )

        spot_incomplete = spot_px_failed or unpriced_spot_token
        if is_unified:
            effective_perp_eq: float | None = (
                None if spot_incomplete else max(perps_eq, spot_usdc_total) + non_usdc_spot_usd
            )
            free_margin_usd = max(0.0, spot_usdc_total - spot_usdc_hold)
            spot_total_usd: float | None = None if spot_incomplete else spot_usdc_total + non_usdc_spot_usd
            total_net_worth_usd: float | None = (
                None
                if (effective_perp_eq is None or vaults_failed)
                else effective_perp_eq + vaults_total_usd
            )
        else:
            effective_perp_eq = perps_eq
            free_margin_usd = withdrawable if withdrawable > 0 else max(0.0, perps_eq - used_margin)
            spot_total_usd = None if spot_incomplete else spot_usdc_total + non_usdc_spot_usd
            total_net_worth_usd = (
                None
                if (spot_total_usd is None or vaults_failed)
                else perps_eq + spot_total_usd + vaults_total_usd
            )

        gross_leverage = (
            (effective_gross_ntl / effective_perp_eq)
            if (effective_perp_eq is not None and effective_perp_eq > 0.01)
            else 0.0
        )

        # Parse Resting Open Orders
        oo_failed = oo_raw is None
        open_orders: list[dict[str, Any]] = []
        if isinstance(oo_raw, list):
            for oo in oo_raw:
                if not isinstance(oo, dict):
                    continue
                coin = str(oo.get("coin") or "").strip()
                side_raw = str(oo.get("side") or "").upper()
                px = _f(oo.get("limitPx"))
                sz = _f(oo.get("sz"))
                orig_sz = _f(oo.get("origSz"), sz)
                tif = str(oo.get("tif") or "")
                otype = str(oo.get("orderType") or "Limit")
                ts_ms = int(oo.get("timestamp") or 0)
                open_orders.append(
                    {
                        "oid": oo.get("oid"),
                        "coin": coin,
                        "side": "BUY" if side_raw == "B" else "SELL" if side_raw == "A" else side_raw,
                        "limit_px": px,
                        "sz": sz,
                        "orig_sz": orig_sz,
                        "filled_sz": max(0.0, orig_sz - sz),
                        "notional_usd": round(px * sz, 2),
                        "order_type": otype,
                        "tif": tif,
                        "is_alo": tif.lower() == "alo" or "post only" in otype.lower(),
                        "reduce_only": bool(oo.get("reduceOnly")),
                        "is_trigger": bool(oo.get("isTrigger")),
                        "timestamp_ms": ts_ms,
                        "timestamp_utc": _fmt_utc_sec(ts_ms / 1000.0) if ts_ms > 0 else None,
                    }
                )
        open_orders.sort(key=lambda r: -int(r["timestamp_ms"] or 0))

        # Parse Latest Fills (top 25 newest), converting non-USD feeToken quantities to USD when priced
        recent_fills: list[dict[str, Any]] = []
        if isinstance(fills_raw, list):
            sorted_fills = sorted(
                (f for f in fills_raw if isinstance(f, dict)),
                key=lambda x: int(x.get("time") or 0),
                reverse=True,
            )[:25]
            for fl in sorted_fills:
                px = _f(fl.get("px"))
                sz = _f(fl.get("sz"))
                t_ms = int(fl.get("time") or 0)
                side_raw = str(fl.get("side") or "").upper()
                crossed = bool(fl.get("crossed"))
                coin_str = str(fl.get("coin") or "").strip()
                fee_raw = _f(fl.get("fee"))
                fee_token = str(fl.get("feeToken") or "USDC").strip() or "USDC"
                if fee_token.upper() in _USD_STABLES:
                    fee_px: float | None = 1.0
                elif fee_token in spot_px_map and spot_px_map[fee_token] > 0:
                    fee_px = spot_px_map[fee_token]
                elif fee_token in perp_meta and _f(perp_meta[fee_token].get("mark_px")) > 0:
                    fee_px = _f(perp_meta[fee_token].get("mark_px"))
                elif fee_token == coin_str and px > 0:
                    fee_px = px
                else:
                    fee_px = None
                fee_usd = round(fee_raw * fee_px, 4) if fee_px is not None else None
                recent_fills.append(
                    {
                        "tid": fl.get("tid"),
                        "oid": fl.get("oid"),
                        "coin": coin_str,
                        "dir": str(fl.get("dir") or ""),
                        "side": "BUY" if side_raw == "B" else "SELL" if side_raw == "A" else side_raw,
                        "px": px,
                        "sz": sz,
                        "notional_usd": round(px * sz, 2),
                        "fee_raw": round(fee_raw, 6),
                        "fee_usd": fee_usd,
                        "fee_token": fee_token,
                        "closed_pnl_usd": round(_f(fl.get("closedPnl")), 4),
                        "is_maker": not crossed,
                        "time_ms": t_ms,
                        "time_utc": _fmt_utc_sec(t_ms / 1000.0) if t_ms > 0 else None,
                    }
                )

        result: dict[str, Any] = {
            "observed_at_utc": _fmt_utc_sec(wall_now),
            "observed_at_ms": int(wall_now * 1000),
            "network": net,
            "account_address": norm_addr,
            "account_mode": abstraction or ("unifiedAccount" if is_unified else "standard"),
            "is_unified_account": is_unified,
            "degraded_sections": list(degraded_sections),
            "cache_hit": False,
            "cache_age_s": 0.0,
            "cache_ttl_s": ttl_s,
            "summary": {
                "total_net_worth_usd": round(total_net_worth_usd, 2) if total_net_worth_usd is not None else None,
                "perp_equity_usd": round(effective_perp_eq, 2) if effective_perp_eq is not None else None,
                "raw_perp_account_value_usd": round(perps_eq, 2),
                "free_margin_usd": round(free_margin_usd, 2),
                "withdrawable_usd": round(withdrawable, 2),
                "margin_used_usd": round(used_margin, 2),
                "maintenance_margin_usd": round(maint_margin, 2),
                "gross_notional_usd": round(effective_gross_ntl, 2),
                "net_delta_usd": round(net_delta_usd, 2),
                "gross_leverage": round(gross_leverage, 3),
                "unrealized_pnl_usd": round(total_upnl, 2),
                "spot_total_usd": round(spot_total_usd, 2) if spot_total_usd is not None else None,
                "spot_non_usdc_usd": None if spot_incomplete else round(non_usdc_spot_usd, 2),
                "vaults_equity_usd": None if vaults_failed else round(vaults_total_usd, 2),
                "open_positions_count": len(positions),
                "open_orders_count": None if oo_failed else len(open_orders),
            },
            "positions": positions,
            "open_orders": open_orders,
            "spot_balances": spot_balances,
            "vaults": vaults,
            "subaccounts": subaccounts,
            "recent_fills": recent_fills,
        }
        if not degraded_sections:
            done_mono = time.monotonic()
            self._cache_put(cache_key, result, done_mono)
        return result



__all__ = ["LiveDeskService"]
