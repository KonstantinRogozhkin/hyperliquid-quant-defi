"""Live Testnet account-risk, HIP-3 collateral, HWM persistence, and cancel-confirmation guards."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
import math
from pathlib import Path
from typing import Any

from hl_quant.execution_core import PaperL2QueueAdapter


def _is_cancel_status_confirmed(status_val: Any) -> bool:
    """Return True iff an exchange cancel status confirms the order is cancelled or already gone."""
    if isinstance(status_val, str):
        low = status_val.strip().lower()
        return (
            low in {"success", "ok", "canceled", "cancelled"}
            or "already canceled" in low
            or "never placed" in low
            or "already filled" in low
            or "unknown order" in low
        )
    if isinstance(status_val, Mapping):
        if "error" in status_val:
            err = str(status_val.get("error") or "").strip().lower()
            return (
                "already canceled" in err
                or "never placed" in err
                or "already filled" in err
                or "unknown order" in err
            )
        st_tok = str(status_val.get("status") or "").strip().lower()
        if st_tok in {"err", "error", "failed", "rejected"}:
            return False
        if "response" in status_val and isinstance(status_val["response"], Mapping):
            inner = status_val["response"]
            if str(inner.get("status") or "").strip().lower() != "ok":
                return False
            data = inner.get("response", {}).get("data") if isinstance(inner.get("response"), Mapping) else None
            statuses = data.get("statuses") if isinstance(data, Mapping) else None
            if isinstance(statuses, list):
                return bool(statuses) and all(_is_cancel_status_confirmed(s) for s in statuses)
            return True
        if st_tok in {"ok", "success", "canceled", "cancelled"}:
            return True
    return False


def extract_unconfirmed_cancel_orders(
    resting_orders: Sequence[tuple[int, str]],
    envelopes: Any,
) -> list[tuple[int, str]]:
    """Return any ``(oid, cloid)`` pairs whose live cancellation was NOT confirmed by ``envelopes``."""
    orders = [(int(oid), str(cloid)) for oid, cloid in resting_orders]
    if not orders:
        return []
    if not isinstance(envelopes, list) or not envelopes:
        return orders

    confirmed_oids: set[int] = set()
    used_structured = False
    for env in envelopes:
        if not isinstance(env, Mapping):
            continue
        if isinstance(env.get("response"), Mapping):
            used_structured = True
            inner = env["response"]
            if str(inner.get("status") or "").strip().lower() != "ok":
                continue
            resp_body = inner.get("response")
            data = resp_body.get("data") if isinstance(resp_body, Mapping) else None
            statuses = data.get("statuses") if isinstance(data, Mapping) else None
            if isinstance(statuses, list):
                reqs = env.get("requests")
                req_oids: list[int] = []
                if isinstance(reqs, list) and reqs:
                    for r in reqs:
                        if isinstance(r, Mapping) and r.get("oid") is not None:
                            req_oids.append(int(r["oid"]))
                elif env.get("oid") is not None:
                    req_oids.append(int(env["oid"]))
                else:
                    req_oids = [oid for oid, _ in orders]
                for req_oid, st_item in zip(req_oids, statuses, strict=False):
                    if _is_cancel_status_confirmed(st_item):
                        confirmed_oids.add(int(req_oid))
            elif env.get("oid") is not None:
                confirmed_oids.add(int(env["oid"]))
        elif env.get("oid") is not None:
            used_structured = True
            if _is_cancel_status_confirmed(env):
                confirmed_oids.add(int(env["oid"]))

    if not used_structured and len(envelopes) == len(orders):
        for (oid, _), env in zip(orders, envelopes, strict=False):
            if _is_cancel_status_confirmed(env):
                confirmed_oids.add(int(oid))

    return [(oid, cloid) for oid, cloid in orders if oid not in confirmed_oids]


def fetch_testnet_account_positions(
    account_address: str,
    *,
    coins: Sequence[str] | None = None,
    timeout_s: float = 3.0,
) -> dict[str, float] | None:
    """Fetch live signed per-coin inventory from hard-pinned Hyperliquid Testnet ``clearinghouseState``."""
    acct = fetch_testnet_live_account_snapshot(account_address, coins=coins, timeout_s=timeout_s)
    return dict(acct.positions_sz) if acct is not None else None


def fetch_testnet_live_account_bundle(
    account_address: str,
    *,
    coins: Sequence[str] | None = None,
    timeout_s: float = 3.0,
) -> tuple[Any, dict[str, Any]] | None:
    """Fetch hard-pinned Testnet ``(AccountSnapshot, hip3_dex_accounts)`` (positions, open orders, per-DEX margin)."""
    addr = str(account_address or "").strip()
    if not addr:
        return None
    hip3_dexes = sorted(
        {
            str(c).split(":", 1)[0].strip().lower()
            for c in (coins or ())
            if ":" in str(c) and str(c).split(":", 1)[0].strip()
        }
    )
    try:
        import httpx
        from hl_quant.hl_testnet_executor import TESTNET_API_URL, fetch_testnet_account
        from hl_quant.risk.violations import AccountSnapshot

        with httpx.Client(timeout=timeout_s) as client:
            acct = fetch_testnet_account(client, addr)
            if not hip3_dexes:
                return acct, {}
            merged_pos = dict(acct.positions_sz)
            merged_ntl = dict(acct.position_notional_usd)
            merged_oo: list[dict[str, Any]] = [dict(o) for o in (acct.open_orders or []) if isinstance(o, Mapping)]
            seen_oids: set[int] = {
                int(o["oid"]) for o in merged_oo if o.get("oid") is not None and str(o["oid"]).lstrip("-").isdigit()
            }
            dex_accounts: dict[str, Any] = {}
            for dex in hip3_dexes:
                resp = client.post(
                    f"{TESTNET_API_URL}/info",
                    json={"type": "clearinghouseState", "user": addr, "dex": dex},
                )
                if resp.status_code != 200:
                    return None
                payload = resp.json()
                if not isinstance(payload, Mapping):
                    return None
                raw_positions = payload.get("assetPositions")
                if raw_positions is not None and not isinstance(raw_positions, list):
                    return None
                dex_pos: dict[str, float] = {}
                dex_ntl: dict[str, float] = {}
                for row in raw_positions or ():
                    if not isinstance(row, Mapping):
                        continue
                    pos = row.get("position") if isinstance(row.get("position"), Mapping) else row
                    coin = str(pos.get("coin") or "").strip()
                    if not coin:
                        continue
                    if ":" not in coin:
                        coin = f"{dex}:{coin}"
                    try:
                        szi = float(pos.get("szi", 0.0))
                    except (TypeError, ValueError):
                        continue
                    if math.isfinite(szi) and abs(szi) > 1e-12:
                        merged_pos[coin] = szi
                        dex_pos[coin] = szi
                        try:
                            pval = abs(float(pos.get("positionValue", 0.0) or 0.0))
                            if pval <= 0.0:
                                pval = abs(szi) * abs(float(pos.get("entryPx", 0.0) or 0.0))
                            if math.isfinite(pval) and pval > 0.0:
                                signed_v = math.copysign(pval, szi)
                                merged_ntl[coin] = signed_v
                                dex_ntl[coin] = signed_v
                        except (TypeError, ValueError):
                            pass

                dex_orders: list[Any] | None = None
                for oo_type in ("frontendOpenOrders", "openOrders"):
                    try:
                        oo_resp = client.post(
                            f"{TESTNET_API_URL}/info",
                            json={"type": oo_type, "user": addr, "dex": dex},
                        )
                        if oo_resp.status_code == 200:
                            oo_val = oo_resp.json()
                            if isinstance(oo_val, list):
                                dex_orders = oo_val
                                break
                    except Exception:
                        continue
                if dex_orders is None:
                    return None
                dex_oo: list[dict[str, Any]] = []
                for row in dex_orders:
                    if not isinstance(row, Mapping):
                        continue
                    o_copy = dict(row)
                    o_coin = str(o_copy.get("coin") or "").strip()
                    if o_coin and ":" not in o_coin:
                        o_copy["coin"] = f"{dex}:{o_coin}"
                    dex_oo.append(o_copy)
                    raw_oid = o_copy.get("oid")
                    if raw_oid is not None:
                        try:
                            oid_i = int(raw_oid)
                            if oid_i in seen_oids:
                                continue
                            seen_oids.add(oid_i)
                        except (TypeError, ValueError):
                            pass
                    merged_oo.append(o_copy)

                margin = payload.get("marginSummary") if isinstance(payload.get("marginSummary"), Mapping) else {}
                try:
                    dex_eq = float(margin.get("accountValue", 0.0) or 0.0)
                    dex_used = float(margin.get("totalMarginUsed", 0.0) or 0.0)
                except (TypeError, ValueError):
                    dex_eq, dex_used = 0.0, 0.0
                dex_accounts[dex] = AccountSnapshot(
                    equity_usd=dex_eq,
                    free_margin_usd=max(0.0, dex_eq - dex_used),
                    positions_sz=dex_pos,
                    open_orders=dex_oo,
                    observed_at_ms=acct.observed_at_ms,
                    position_notional_usd=dex_ntl,
                    perps_equity_usd=dex_eq,
                    is_unified=bool(acct.is_unified),
                )
            return (
                replace(acct, positions_sz=merged_pos, position_notional_usd=merged_ntl, open_orders=merged_oo),
                dex_accounts,
            )
    except Exception:
        return None


def fetch_testnet_live_account_snapshot(
    account_address: str,
    *,
    coins: Sequence[str] | None = None,
    timeout_s: float = 3.0,
) -> Any | None:
    """Fetch a live hard-pinned Testnet ``AccountSnapshot`` (equity, free margin, perp + HIP-3 positions/orders)."""
    bundle = fetch_testnet_live_account_bundle(account_address, coins=coins, timeout_s=timeout_s)
    return bundle[0] if bundle is not None else None


def reconcile_live_startup_orders(
    execution_core: Any,
    live_open_orders: Sequence[Mapping[str, Any]] | None,
    *,
    target_coins: Sequence[str],
) -> tuple[dict[str, list[tuple[int, str]]], int, str | None]:
    """Cancel surviving runner-owned live orders on startup; return ``(unconfirmed_by_coin, cancelled_coins, halt_err)``."""
    if live_open_orders is None:
        return {}, 0, "live_startup_reconciliation_unavailable"
    target_set = set(target_coins)
    ledger_cloids: set[str] = set()
    if getattr(execution_core, "ledger", None) is not None:
        try:
            ledger_cloids = {
                o.cloid
                for o in execution_core.ledger.get_open_orders(venue=execution_core.adapter.mode)
                if o.strategy_id == execution_core.strategy_id
            }
        except Exception:
            ledger_cloids = set()
    by_coin: dict[str, list[tuple[int, str]]] = {}
    for row in live_open_orders:
        if not isinstance(row, Mapping):
            continue
        coin = str(row.get("coin") or "").strip()
        raw_oid = row.get("oid")
        cloid = str(row.get("cloid") or "").strip()
        if not coin or raw_oid is None:
            continue
        if coin not in target_set and (not cloid or cloid not in ledger_cloids):
            continue
        try:
            oid_i = int(raw_oid)
        except (TypeError, ValueError):
            continue
        by_coin.setdefault(coin, []).append((oid_i, cloid))

    unconfirmed: dict[str, list[tuple[int, str]]] = {}
    cancelled_coins = 0
    for coin, orders in by_coin.items():
        payload = [{"coin": coin, "oid": oid, "cloid": cl} for oid, cl in orders]
        try:
            envs = execution_core.adapter.cancel_all_open_orders(payload, fast=True)
            rem = extract_unconfirmed_cancel_orders(orders, envs)
        except Exception:
            rem = list(orders)
        if rem:
            unconfirmed[coin] = rem
        else:
            cancelled_coins += 1
    return unconfirmed, cancelled_coins, None


def _resolve_hwm_path(data_root: Path | None) -> Path | None:
    if data_root is None:
        return None
    for p in (
        data_root / "hl_testnet_hwm.json",
        data_root / "paper" / "hl_testnet_hwm.json",
        data_root.parent / "hl_testnet_hwm.json",
    ):
        if p.is_file():
            return p
    return data_root / "hl_testnet_hwm.json"


def _load_hwm_and_capital_base(data_root: Path | None) -> tuple[float, float | None]:
    """Read persisted HWM and net external capital baseline from the executor's ``hl_testnet_hwm.json``."""
    p = _resolve_hwm_path(data_root)
    if p is None or not p.is_file():
        return 0.0, None
    from hl_quant.hl_testnet_executor import load_high_water_mark, load_hwm_net_flow

    hwm_v = float(load_high_water_mark(p))
    cap_v = load_hwm_net_flow(p)
    if cap_v is not None and cap_v <= 0.0:
        cap_v = None
    return max(0.0, hwm_v), cap_v


def _fetch_live_net_external_flow(adapter: Any, *, timeout_s: float = 3.0) -> float | None:
    inner = getattr(adapter, "_inner", None)
    for cand in (adapter, inner):
        fn = getattr(cand, "fetch_net_external_flow_usd", None)
        if callable(fn):
            try:
                val = fn()
                return float(val) if val is not None and math.isfinite(float(val)) else None
            except Exception:
                return None
    addr = str(getattr(adapter, "account_address", None) or getattr(inner, "account_address", None) or "").strip()
    if not addr:
        return None
    try:
        import httpx
        from hl_quant import hl_post_trade_attribution as pta

        with httpx.Client(timeout=timeout_s) as client:
            ledger = pta.fetch_all_user_ledger_updates(client, addr)
        flow = pta.net_external_usdc_flow_usd(ledger, addr)
        return float(flow) if (flow is not None and math.isfinite(float(flow))) else 0.0
    except Exception:
        return None


def _persist_live_hwm_if_higher(
    data_root: Path | None,
    *,
    candidate_hwm_usd: float,
    equity_usd: float,
    adapter: Any | None = None,
    timeout_s: float = 3.0,
) -> float:
    """Atomically persist a newly ratcheted live HWM while reconciling external flows via ``hwm_persist_allowed``."""
    p = _resolve_hwm_path(data_root)
    if p is None or not math.isfinite(candidate_hwm_usd) or candidate_hwm_usd <= 0.0:
        return max(0.0, candidate_hwm_usd if math.isfinite(candidate_hwm_usd) else 0.0)
    from hl_quant.hl_testnet_executor import (
        flow_adjusted_high_water_mark,
        hwm_file_lock,
        hwm_persist_allowed,
        load_high_water_mark,
        load_hwm_last_equity,
        load_hwm_net_flow,
        save_high_water_mark,
    )

    cur_flow = _fetch_live_net_external_flow(adapter, timeout_s=timeout_s) if adapter is not None else None
    try:
        with hwm_file_lock(p):
            disk_hwm = float(load_high_water_mark(p)) if p.is_file() else 0.0
            disk_flow = load_hwm_net_flow(p) if p.is_file() else None
            prev_last_eq = load_hwm_last_equity(p) if p.is_file() else None
            if not hwm_persist_allowed(cur_flow, disk_flow):
                return max(disk_hwm, float(candidate_hwm_usd))
            adj_disk_hwm = flow_adjusted_high_water_mark(
                disk_hwm, disk_flow, cur_flow, current_equity_usd=equity_usd, pre_flow_equity_usd=prev_last_eq
            )
            eff_hwm = max(adj_disk_hwm, float(candidate_hwm_usd))
            if eff_hwm > adj_disk_hwm + 1e-6 or (cur_flow is not None and cur_flow != disk_flow):
                save_high_water_mark(
                    p,
                    eff_hwm,
                    net_external_flow_usd=cur_flow,
                    last_equity_usd=equity_usd if (math.isfinite(equity_usd) and equity_usd > 0.0) else None,
                )
            return eff_hwm
    except OSError:
        return float(candidate_hwm_usd)


class LiveInventoryTracker:
    """Fail-closed live Testnet account-risk & inventory gate for the low-latency quote loop."""

    def __init__(
        self,
        *,
        refresh_ttl_ms: int = 5_000,
        max_stale_ms: int = 15_000,
        timeout_s: float = 3.0,
        risk_limits: Any | None = None,
    ) -> None:
        self.refresh_ttl_ms = max(250, int(refresh_ttl_ms))
        self.max_stale_ms = max(self.refresh_ttl_ms, int(max_stale_ms))
        self.timeout_s = max(0.5, float(timeout_s))
        self._risk_limits = risk_limits
        self._account: Any | None = None
        self._dex_accounts: dict[str, Any] = {}
        self._last_ok_ms: int | None = None
        self._covered_dexes: frozenset[str] = frozenset()
        self._high_water_mark_usd: float = 0.0
        self._live_open_oids: frozenset[int] | None = None
        self._live_open_orders: list[dict[str, Any]] | None = None

    @property
    def live_open_orders(self) -> list[dict[str, Any]] | None:
        return list(self._live_open_orders) if self._live_open_orders is not None else None

    def reconcile_live_resting_orders(
        self,
        resting_orders: Sequence[tuple[int, str]],
        *,
        quoted_ts_ms: int,
    ) -> tuple[list[tuple[int, str]], bool]:
        """Prune tracked live OIDs confirmed absent from an exchange snapshot taken AFTER ``quoted_ts_ms``."""
        orders = [(int(oid), str(cloid)) for oid, cloid in resting_orders]
        if (
            not orders
            or self._live_open_oids is None
            or self._last_ok_ms is None
            or self._last_ok_ms <= int(quoted_ts_ms)
        ):
            return orders, False
        still_open = [(oid, cloid) for oid, cloid in orders if oid in self._live_open_oids]
        return still_open, len(still_open) < len(orders)

    def _query_adapter_account(
        self,
        adapter: Any,
        ts_ms: int,
        *,
        coins: Sequence[str] | None = None,
    ) -> tuple[Any, dict[str, Any]] | None:
        inner = getattr(adapter, "_inner", None)
        for cand in (adapter, inner):
            if cand is None:
                continue
            fetch_acct = getattr(cand, "fetch_account", None)
            if callable(fetch_acct):
                try:
                    acct = fetch_acct(ts_ms=ts_ms)
                except TypeError:
                    try:
                        acct = fetch_acct()
                    except Exception:
                        acct = None
                except Exception:
                    acct = None
                if acct is not None and hasattr(acct, "equity_usd") and hasattr(acct, "free_margin_usd") and isinstance(getattr(acct, "positions_sz", None), Mapping):
                    dex_map = getattr(acct, "dex_accounts", None)
                    return acct, dict(dex_map) if isinstance(dex_map, Mapping) else {}
        addr = getattr(adapter, "account_address", None) or getattr(inner, "account_address", None)
        if addr:
            return fetch_testnet_live_account_bundle(str(addr), coins=coins, timeout_s=self.timeout_s)
        return None

    def resolve(
        self,
        execution_core: Any | None,
        *,
        dry_run: bool,
        inventory_by_coin: Mapping[str, float] | None,
        ts_ms: int,
        coins: Sequence[str] | None = None,
        bbo_by_coin: Mapping[str, tuple[float, float, int]] | None = None,
        data_root: Path | None = None,
    ) -> tuple[Mapping[str, float] | None, str | None]:
        """Return ``(inventory_map, halt_reason)`` — enforces live inventory + ``check_kill_switch`` fail-closed."""
        if dry_run or execution_core is None or isinstance(execution_core.adapter, PaperL2QueueAdapter):
            return inventory_by_coin, None

        req_dexes = frozenset(
            str(c).split(":", 1)[0].strip().lower()
            for c in (coins or ())
            if ":" in str(c) and str(c).split(":", 1)[0].strip()
        )
        dexes_covered = req_dexes.issubset(self._covered_dexes)
        acct = self._account
        if not (
            acct is not None
            and self._last_ok_ms is not None
            and dexes_covered
            and 0 <= (ts_ms - self._last_ok_ms) <= self.refresh_ttl_ms
        ):
            fresh_bundle = self._query_adapter_account(execution_core.adapter, ts_ms, coins=coins)
            if fresh_bundle is not None:
                fresh, fresh_dex_accts = fresh_bundle
                acct = fresh
                self._account = fresh
                self._dex_accounts = fresh_dex_accts
                self._last_ok_ms = int(ts_ms)
                self._covered_dexes = req_dexes
                raw_oo = getattr(fresh, "open_orders", None)
                if isinstance(raw_oo, list):
                    self._live_open_orders = [dict(r) for r in raw_oo if isinstance(r, Mapping)]
                    oids_set: set[int] = set()
                    for row in self._live_open_orders:
                        if row.get("oid") is not None:
                            try:
                                oids_set.add(int(row["oid"]))
                            except (TypeError, ValueError):
                                pass
                    self._live_open_oids = frozenset(oids_set)
                else:
                    self._live_open_orders = None
                    self._live_open_oids = None
            elif not (
                acct is not None
                and self._last_ok_ms is not None
                and dexes_covered
                and 0 <= (ts_ms - self._last_ok_ms) <= self.max_stale_ms
            ):
                self._account = None
                self._dex_accounts = {}
                self._last_ok_ms = None
                self._covered_dexes = frozenset()
                self._live_open_oids = None
                self._live_open_orders = None
                return None, "live_inventory_unavailable"

        # Enforce shared account-risk kill switch (drawdown, capital floor, free margin, gross leverage).
        from hl_quant.risk.violations import RiskLimits, check_kill_switch

        eff_limits = self._risk_limits if self._risk_limits is not None else RiskLimits()
        eff_bbo = dict(bbo_by_coin or {})
        eff_ntl = dict(getattr(acct, "position_notional_usd", None) or {})
        for c, sz in (acct.positions_sz or {}).items():
            if abs(float(sz or 0.0)) > 1e-12 and abs(float(eff_ntl.get(c, 0.0) or 0.0)) <= 1e-12:
                bbo_c = eff_bbo.get(c)
                if bbo_c is not None and bbo_c[0] > 0.0 and bbo_c[1] > 0.0:
                    eff_ntl[c] = float(sz) * (0.5 * (bbo_c[0] + bbo_c[1]))
        eff_acct = replace(acct, position_notional_usd=eff_ntl)

        is_unified_acct = bool(getattr(eff_acct, "is_unified", True))
        # On Standard Accounts, native perp collateral only backs native perp positions; builder DEX positions
        # are checked below against their own independent DEX collateral snapshots.
        if not is_unified_acct:
            native_acct = replace(
                eff_acct,
                positions_sz={c: sz for c, sz in eff_acct.positions_sz.items() if ":" not in str(c)},
                position_notional_usd={c: v for c, v in eff_acct.position_notional_usd.items() if ":" not in str(c)},
            )
        else:
            native_acct = eff_acct

        disk_hwm, cap_base = _load_hwm_and_capital_base(data_root)
        eq_val = float(native_acct.equity_usd) if math.isfinite(float(native_acct.equity_usd)) else 0.0
        new_hwm = max(self._high_water_mark_usd, disk_hwm, eq_val if eq_val > 0.0 else 0.0)
        if data_root is not None and new_hwm > disk_hwm + 1e-6:
            new_hwm = _persist_live_hwm_if_higher(
                data_root, candidate_hwm_usd=new_hwm, equity_usd=eq_val, adapter=execution_core.adapter, timeout_s=self.timeout_s
            )
        self._high_water_mark_usd = new_hwm
        violations = list(
            check_kill_switch(
                native_acct,
                {},
                eff_bbo,
                eff_limits,
                high_water_mark_usd=self._high_water_mark_usd,
                now_ms=ts_ms,
                retained_coins=set(native_acct.positions_sz.keys()),
                capital_base_usd=cap_base,
            )
        )
        # Standard Accounts margin each HIP-3 DEX independently: enforce per-DEX collateral/leverage checks too.
        if not is_unified_acct and req_dexes:
            for dex in sorted(req_dexes):
                dex_acct = self._dex_accounts.get(dex)
                if dex_acct is None:
                    violations.append(f"hip3_dex:{dex}:collateral_unavailable")
                    continue
                d_ntl = dict(getattr(dex_acct, "position_notional_usd", None) or {})
                for c, sz in (dex_acct.positions_sz or {}).items():
                    if abs(float(sz or 0.0)) > 1e-12 and abs(float(d_ntl.get(c, 0.0) or 0.0)) <= 1e-12:
                        bbo_c = eff_bbo.get(c)
                        if bbo_c is not None and bbo_c[0] > 0.0 and bbo_c[1] > 0.0:
                            d_ntl[c] = float(sz) * (0.5 * (bbo_c[0] + bbo_c[1]))
                d_eff = replace(dex_acct, position_notional_usd=d_ntl)
                for dv in check_kill_switch(
                    d_eff,
                    {},
                    eff_bbo,
                    eff_limits,
                    high_water_mark_usd=0.0,
                    now_ms=ts_ms,
                    retained_coins=set(d_eff.positions_sz.keys()),
                ):
                    violations.append(f"hip3_dex:{dex}:{dv}")
        eff_inv = inventory_by_coin if inventory_by_coin is not None else eff_acct.positions_sz
        if violations:
            return eff_inv, f"account_risk_gate:{','.join(violations)}"
        return eff_inv, None


