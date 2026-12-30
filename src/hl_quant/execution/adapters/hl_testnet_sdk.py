"""Live Hyperliquid Testnet adapter over ``hyperliquid-python-sdk``.

The endpoint is the ``TESTNET_API_URL`` literal of :mod:`hl_quant.execution.contracts`; there is no parameter to change it.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

from hl_quant.execution.contracts import TESTNET_API_URL
from hl_quant.execution.order_replies import _extract_batch_statuses
from hl_quant.risk.violations import DEFAULT_SPOT_USDC_BUFFER_USD, PlannedOrder

if TYPE_CHECKING:
    from hyperliquid.utils.signing import CancelRequest, ModifyRequest, OrderRequest


class HyperliquidTestnetSDKAdapter:
    """Live Hyperliquid Testnet adapter via ``hyperliquid-python-sdk`` (hard-pinned to Testnet)."""

    def __init__(
        self,
        private_key: str,
        account_address: str,
        *,
        require_agent_wallet: bool = False,
        vault_address: str | None = None,
    ) -> None:
        """``vault_address`` trades a sub-account of ``account_address``: orders, cancels and
        ``scheduleCancel`` then act on that sub-account only, never on the master account."""
        vault = str(vault_address or "").strip() or None
        if vault is not None:
            if not (vault.startswith("0x") and len(vault) == 42 and all(ch in "0123456789abcdefABCDEF" for ch in vault[2:])):
                raise ValueError(f"Invalid sub-account vault_address: {vault_address!r}")
            if vault.lower() == str(account_address).strip().lower():
                raise ValueError("vault_address must be a sub-account, not the master account itself")
        try:
            from eth_account import Account
            from hyperliquid.exchange import Exchange
        except ImportError as exc:
            raise RuntimeError("Install hyperliquid-python-sdk to submit live Testnet orders") from exc
        wallet = Account.from_key(private_key)
        self.signer_address = str(wallet.address).lower()
        self.account_address = str(account_address).lower()
        self.vault_address = vault.lower() if vault is not None else None
        self.is_agent_wallet = self.signer_address != self.account_address
        if require_agent_wallet and not self.is_agent_wallet:
            raise ValueError(
                "Refusing live execution with master wallet key; configure a trade-only Hyperliquid API/Agent Wallet"
            )
        self.api_url = TESTNET_API_URL
        self._exchange = Exchange(
            wallet,
            base_url=TESTNET_API_URL,
            account_address=vault or account_address,
            vault_address=vault,
            timeout=10.0,
        )

    @staticmethod
    def _build_sdk_cloid(cloid_str: str | None) -> Any:
        if not cloid_str:
            return None
        try:
            from hyperliquid.utils.types import Cloid

            return Cloid.from_str(str(cloid_str))
        except Exception:
            return None

    def place_alo_order(self, order: PlannedOrder) -> dict[str, Any]:
        cloid_obj = self._build_sdk_cloid(order.cloid)
        if cloid_obj is not None:
            try:
                resp = self._exchange.order(
                    name=order.coin,
                    is_buy=(order.side == "buy"),
                    sz=order.sz,
                    limit_px=order.limit_px,
                    order_type={"limit": {"tif": "Alo"}},
                    reduce_only=order.reduce_only,
                    cloid=cloid_obj,
                )
            except TypeError:
                resp = self._exchange.order(
                    name=order.coin,
                    is_buy=(order.side == "buy"),
                    sz=order.sz,
                    limit_px=order.limit_px,
                    order_type={"limit": {"tif": "Alo"}},
                    reduce_only=order.reduce_only,
                )
        else:
            resp = self._exchange.order(
                name=order.coin,
                is_buy=(order.side == "buy"),
                sz=order.sz,
                limit_px=order.limit_px,
                order_type={"limit": {"tif": "Alo"}},
                reduce_only=order.reduce_only,
            )
        return {"mode": "testnet_live", "order": order.to_dict(), "response": resp}

    def place_ioc_order(self, order: PlannedOrder) -> dict[str, Any]:
        cloid_obj = self._build_sdk_cloid(order.cloid)
        if cloid_obj is not None:
            try:
                resp = self._exchange.order(
                    name=order.coin,
                    is_buy=(order.side == "buy"),
                    sz=order.sz,
                    limit_px=order.limit_px,
                    order_type={"limit": {"tif": "Ioc"}},
                    reduce_only=order.reduce_only,
                    cloid=cloid_obj,
                )
            except TypeError:
                resp = self._exchange.order(
                    name=order.coin,
                    is_buy=(order.side == "buy"),
                    sz=order.sz,
                    limit_px=order.limit_px,
                    order_type={"limit": {"tif": "Ioc"}},
                    reduce_only=order.reduce_only,
                )
        else:
            resp = self._exchange.order(
                name=order.coin,
                is_buy=(order.side == "buy"),
                sz=order.sz,
                limit_px=order.limit_px,
                order_type={"limit": {"tif": "Ioc"}},
                reduce_only=order.reduce_only,
            )
        return {"mode": "testnet_live", "order": {**order.to_dict(), "tif": "Ioc"}, "response": resp}

    def cancel_all_open_orders(self, open_orders: list[dict[str, Any]], *, fast: bool = False) -> list[dict[str, Any]]:
        reqs: list[CancelRequest] = [
            {"coin": str(o.get("coin") or ""), "oid": int(o["oid"])}
            for o in open_orders
            if o.get("coin") and o.get("oid") is not None
        ]
        if not reqs:
            return []
        # Official Hyperliquid SDK cancel/bulk_cancel uses canonical {"a": asset, "o": oid} L1 actions
        # prioritized in the HyperCore mempool; never inject non-standard action fields that break signing.
        if len(reqs) == 1:
            resp = self._exchange.cancel(reqs[0]["coin"], reqs[0]["oid"])
            return [{"mode": "testnet_live", "fast": bool(fast), "coin": reqs[0]["coin"], "oid": reqs[0]["oid"], "response": resp}]
        resp = self._exchange.bulk_cancel(reqs)
        return [{"mode": "testnet_live", "fast": bool(fast), "bulk_count": len(reqs), "requests": reqs, "response": resp}]

    def place_bulk_alo_orders(self, orders: list[PlannedOrder]) -> list[dict[str, Any]]:
        if not orders:
            return []
        # HyperCore mempool validators prioritize pure ALO batches; mixing GTC/IOC strips priority.
        if any(str(o.tif) != "Alo" for o in orders):
            raise ValueError("place_bulk_alo_orders requires a pure ALO batch (mixing GTC/IOC forfeits HyperCore mempool priority)")
        if len(orders) == 1:
            return [self.place_alo_order(orders[0])]
        reqs: list[OrderRequest] = []
        for o in orders:
            req: OrderRequest = {
                "coin": o.coin,
                "is_buy": o.side == "buy",
                "sz": o.sz,
                "limit_px": o.limit_px,
                "order_type": {"limit": {"tif": "Alo"}},
                "reduce_only": o.reduce_only,
            }
            cloid_obj = self._build_sdk_cloid(o.cloid)
            if cloid_obj is not None:
                req["cloid"] = cloid_obj
            reqs.append(req)
        resp = self._exchange.bulk_orders(reqs)
        statuses, err_msg = _extract_batch_statuses(resp, len(orders))
        out: list[dict[str, Any]] = []
        for idx, o in enumerate(orders):
            if err_msg is not None:
                item_resp: dict[str, Any] = {"status": "err", "response": err_msg}
            else:
                st = [statuses[idx]] if idx < len(statuses) else []
                item_resp = {"status": (resp or {}).get("status", "ok"), "response": {"data": {"statuses": st}}}
            out.append({"mode": "testnet_live", "order": o.to_dict(), "response": item_resp})
        return out

    def modify_bulk_alo_orders(self, modifications: list[tuple[int, PlannedOrder]]) -> list[dict[str, Any]]:
        if not modifications:
            return []
        if any(str(o.tif) != "Alo" for _, o in modifications):
            raise ValueError("modify_bulk_alo_orders requires pure ALO orders")
        reqs: list[ModifyRequest] = []
        for oid, o in modifications:
            ord_spec: dict[str, Any] = {"coin": o.coin, "is_buy": o.side == "buy", "sz": o.sz, "limit_px": o.limit_px, "order_type": {"limit": {"tif": "Alo"}}, "reduce_only": o.reduce_only}
            if (cloid_obj := self._build_sdk_cloid(o.cloid)) is not None:
                ord_spec["cloid"] = cloid_obj
            reqs.append({"oid": int(oid), "order": ord_spec})  # type: ignore[arg-type]
        resp = self._exchange.bulk_modify_orders_new(reqs)
        statuses, err_msg = _extract_batch_statuses(resp, len(modifications))
        out: list[dict[str, Any]] = []
        for idx, (oid, o) in enumerate(modifications):
            if err_msg is not None:
                item_resp: dict[str, Any] = {"status": "err", "response": err_msg}
            else:
                st = [statuses[idx]] if idx < len(statuses) else []
                item_resp = {"status": (resp or {}).get("status", "ok"), "response": {"data": {"statuses": st}}}
            out.append({"mode": "testnet_live", "prev_oid": int(oid), "order": o.to_dict(), "response": item_resp})
        return out

    def set_leverage(self, coin: str, leverage: int, *, is_cross: bool) -> dict[str, Any]:
        resp = self._exchange.update_leverage(leverage=int(leverage), name=coin, is_cross=is_cross)
        return {"mode": "testnet_live", "coin": coin, "leverage": int(leverage), "is_cross": is_cross, "response": resp}

    def schedule_cancel(self, trigger_time_ms: int | None) -> dict[str, Any]:
        """Set or disarm Hyperliquid native exchange-side Dead Man's Switch."""
        resp = self._exchange.schedule_cancel(trigger_time_ms)
        return {"mode": "testnet_live", "time": trigger_time_ms, "response": resp}

    def transfer_spot_usdc_to_perps(
        self,
        amount_usd: float,
        *,
        available_spot_usdc_usd: float | None = None,
        spot_buffer_usd: float = DEFAULT_SPOT_USDC_BUFFER_USD,
    ) -> dict[str, Any]:
        """Explicit opt-in Testnet-only Spot USDC -> Perps ``usdClassTransfer`` (hard-pinned to Testnet)."""
        api_url = str(getattr(self, "api_url", TESTNET_API_URL) or "")
        exch_base = str(getattr(self._exchange, "base_url", "") or "")
        if api_url != TESTNET_API_URL or exch_base != TESTNET_API_URL:
            raise ValueError(
                f"transfer_spot_usdc_to_perps is hard-pinned to {TESTNET_API_URL} "
                f"(got api_url={api_url!r}, base_url={exch_base!r})"
            )
        if not math.isfinite(amount_usd) or amount_usd <= 0.0:
            raise ValueError(f"invalid transfer amount_usd={amount_usd!r}")
        buf = max(0.0, float(spot_buffer_usd)) if math.isfinite(spot_buffer_usd) else DEFAULT_SPOT_USDC_BUFFER_USD
        eff_amt = float(amount_usd)
        if available_spot_usdc_usd is not None:
            if not math.isfinite(available_spot_usdc_usd) or available_spot_usdc_usd <= buf:
                return {
                    "mode": "testnet_live",
                    "action": "usdClassTransfer",
                    "to_perp": True,
                    "testnet_url": TESTNET_API_URL,
                    "amount_usd": 0.0,
                    "available_spot_usdc_usd": round(float(available_spot_usdc_usd), 2) if math.isfinite(available_spot_usdc_usd) else 0.0,
                    "spot_buffer_usd": round(buf, 2),
                    "status": "skipped_below_spot_buffer",
                    "transferred": False,
                }
            eff_amt = min(eff_amt, available_spot_usdc_usd - buf)
        eff_amt = math.floor(eff_amt * 100.0 + 1e-9) / 100.0
        if eff_amt <= 0.0:
            return {
                "mode": "testnet_live",
                "action": "usdClassTransfer",
                "to_perp": True,
                "testnet_url": TESTNET_API_URL,
                "amount_usd": 0.0,
                "spot_buffer_usd": round(buf, 2),
                "status": "skipped_zero_amount",
                "transferred": False,
            }
        resp = self._exchange.usd_class_transfer(eff_amt, to_perp=True)
        ok = isinstance(resp, dict) and str(resp.get("status") or "").lower() == "ok"
        return {
            "mode": "testnet_live",
            "action": "usdClassTransfer",
            "to_perp": True,
            "testnet_url": TESTNET_API_URL,
            "amount_usd": round(eff_amt, 2),
            "available_spot_usdc_usd": round(float(available_spot_usdc_usd), 2) if available_spot_usdc_usd is not None else None,
            "spot_buffer_usd": round(buf, 2),
            "status": "ok" if ok else "err",
            "transferred": bool(ok),
            "response": resp,
        }
