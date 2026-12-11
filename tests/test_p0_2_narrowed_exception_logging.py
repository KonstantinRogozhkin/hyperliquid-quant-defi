"""P0.2 regression tests: swallowed exceptions are narrowed and logged with redacted context.

Covers the execution/risk paths whose ``except Exception: pass`` blocks were narrowed or
given secret-safe ``logger.warning`` calls, and checks that fail-closed outcomes are unchanged.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pandas as pd
import pytest

from hl_quant import hl_autopilot as ap
from hl_quant import hl_mm_avellaneda_stoikov as mm
from hl_quant import hl_testnet_executor as ex
from hl_quant.api.app import sanitize_json
from hl_quant.log_safety import redact_log_text, safe_exc_summary

FAKE_KEY = "ab" * 32  # 64-hex string shaped like a private key
FAKE_ADDR = "0x" + "1234567890" * 4
FAKE_BOT_TOKEN = "bot123456:" + "A" * 30


# --------------------------------------------------------------------------- log_safety


def test_safe_exc_summary_redacts_keys_tokens_and_addresses() -> None:
    exc = RuntimeError(f"sign failed key={FAKE_KEY} wallet={FAKE_ADDR} tg={FAKE_BOT_TOKEN}")
    out = safe_exc_summary(exc)
    assert out.startswith("RuntimeError: ")
    assert FAKE_KEY not in out
    assert FAKE_ADDR not in out
    assert FAKE_BOT_TOKEN not in out
    assert "0x[REDACTED_KEY]" in out
    assert "0x1234...7890" in out
    assert "bot[REDACTED]" in out


def test_safe_exc_summary_truncates_and_survives_broken_str() -> None:
    long_exc = ValueError("x" * 1_000)
    assert len(safe_exc_summary(long_exc, max_len=50)) <= len("ValueError: ") + 50

    class _BrokenStr(Exception):
        def __str__(self) -> str:  # pragma: no cover - exercised via safe_exc_summary
            raise RuntimeError("boom")

    assert safe_exc_summary(_BrokenStr()) == "_BrokenStr"
    assert redact_log_text("0x" + "0" * 64) == "0x[REDACTED_KEY]"


# --------------------------------------------------------------------------- executor: reconcile cancel


class _CancelRaisesAdapter:
    def __init__(self) -> None:
        self.cancel_calls = 0

    def cancel_all_open_orders(self, open_orders: list[dict[str, Any]], *, fast: bool = False) -> list[dict[str, Any]]:
        self.cancel_calls += 1
        raise RuntimeError(f"sdk rejected cancel for signer {FAKE_KEY}")


def test_reconcile_unconfirmed_cancel_failure_stays_fail_closed_and_logs_redacted(
    caplog: pytest.LogCaptureFixture,
) -> None:
    now_ms = 1_700_000_000_000
    meta = {
        "BTC": ex.AssetSpec("BTC", sz_decimals=5, max_leverage=40),
        "WIF": ex.AssetSpec("WIF", sz_decimals=0, max_leverage=10),
    }
    bbo = {"BTC": (60_000.0, 60_002.0, now_ms), "WIF": (1.0, 1.001, now_ms)}
    resting = [{"coin": "WIF", "oid": 7, "side": "A", "sz": "10", "limitPx": "1.01", "reduceOnly": False}]

    def _acct() -> ex.AccountSnapshot:
        return ex.AccountSnapshot(
            equity_usd=1_000.0,
            free_margin_usd=1_000.0,
            positions_sz={},
            open_orders=list(resting),
            observed_at_ms=now_ms,
        )

    adapter = _CancelRaisesAdapter()
    with caplog.at_level(logging.WARNING, logger="hl_quant.hl_testnet_executor"):
        rec = ex.reconcile_unhedged_leg_imbalance(
            adapter,  # type: ignore[arg-type]
            meta,
            {"BTC": 0.0, "WIF": 0.0},
            fetch_account_fn=_acct,
            fetch_bbo_fn=lambda cs: {c: bbo[c] for c in cs if c in bbo},
            leg_chase_timeout_s=0.0,
            cancel_unconfirmed_coins={"WIF"},
        )

    assert adapter.cancel_calls == 1
    # The swallowed SDK error must not mark the leg as hedged: the re-fetched account still shows it resting.
    assert rec["status"] == "cancel_unconfirmed"
    assert any(a["action"] == "retry_cancel_unconfirmed_first_leg" for a in rec["actions"])
    msgs = [r.getMessage() for r in caplog.records if "retry_cancel_unconfirmed_first_leg_failed" in r.getMessage()]
    assert msgs, "cancel failure must be logged"
    assert "RuntimeError" in msgs[0]
    assert FAKE_KEY not in caplog.text


# --------------------------------------------------------------------------- executor: pair controller state


def test_pair_controller_corrupt_state_logs_and_starts_empty(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    state = tmp_path / "pair_state.json"
    state.write_text("{not valid json", encoding="utf-8")
    with caplog.at_level(logging.WARNING, logger="hl_quant.hl_testnet_executor"):
        ctrl = ex.PairExecutionController.load_state(state, default_unhedged_ttl_s=42.0)
    assert ctrl.pairs == {}
    assert ctrl.default_unhedged_ttl_s == 42.0
    assert "pair_execution_state_load_failed" in caplog.text

    caplog.clear()
    state.write_text(json.dumps({"default_unhedged_ttl_s": "not-a-number"}), encoding="utf-8")
    with caplog.at_level(logging.WARNING, logger="hl_quant.hl_testnet_executor"):
        ctrl2 = ex.PairExecutionController.load_state(state, default_unhedged_ttl_s=7.0)
    assert ctrl2.default_unhedged_ttl_s == 7.0
    assert "ValueError" in caplog.text


# --------------------------------------------------------------------------- executor: account snapshot spot pricing


def _account_handler(*, spot_meta_ok: bool, include_hype: bool):
    def handler(req: httpx.Request) -> httpx.Response:
        t = json.loads(req.content)["type"]
        if t == "clearinghouseState":
            return httpx.Response(
                200,
                json={
                    "marginSummary": {"accountValue": "400.0", "totalMarginUsed": "0.0"},
                    "withdrawable": "400.0",
                    "assetPositions": [],
                },
            )
        if t == "userAbstraction":
            return httpx.Response(200, json="disabled")
        if t == "spotClearinghouseState":
            balances = [{"coin": "USDC", "total": "100.0", "hold": "0.0"}, {"coin": "USDT0", "total": "5.0"}]
            if include_hype:
                balances.append({"coin": "HYPE", "total": "10.0"})
            return httpx.Response(200, json={"balances": balances})
        if t == "spotMetaAndAssetCtxs":
            if not spot_meta_ok:
                return httpx.Response(200, content=b"<html>not json</html>")
            return httpx.Response(200, json=[{"tokens": [], "universe": []}, []])
        return httpx.Response(200, json=[])

    return handler


def test_fetch_testnet_account_spot_meta_failure_logs_and_prices_conservatively(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with httpx.Client(transport=httpx.MockTransport(_account_handler(spot_meta_ok=False, include_hype=True))) as c:
        with caplog.at_level(logging.WARNING, logger="hl_quant.hl_testnet_executor"):
            snap_fail = ex.fetch_testnet_account(c, "0xSTD")
    with httpx.Client(transport=httpx.MockTransport(_account_handler(spot_meta_ok=True, include_hype=False))) as c:
        snap_no_hype = ex.fetch_testnet_account(c, "0xSTD")

    assert "testnet_spot_meta_fetch_failed" in caplog.text
    # Unpriced non-stable spot (HYPE) contributes $0 instead of an optimistic guess; stables stay at $1.
    assert snap_fail.equity_usd == pytest.approx(snap_no_hype.equity_usd)


def test_fetch_testnet_account_spot_meta_unexpected_error_propagates() -> None:
    """Narrowed catch: an unexpected error fails the account fetch (fail-closed) instead of being hidden."""

    class _Boom(Exception):
        pass

    base = _account_handler(spot_meta_ok=True, include_hype=True)

    def handler(req: httpx.Request) -> httpx.Response:
        if json.loads(req.content)["type"] == "spotMetaAndAssetCtxs":
            raise _Boom("unexpected")
        return base(req)

    with httpx.Client(transport=httpx.MockTransport(handler)) as c:
        with pytest.raises(_Boom):
            ex.fetch_testnet_account(c, "0xSTD")


# --------------------------------------------------------------------------- MM: verified clearinghouse fetch


class _RaisingHttp:
    def __init__(self, exc: Exception) -> None:
        self.exc = exc
        self.calls = 0

    def post(self, *_args: Any, **_kwargs: Any) -> Any:
        self.calls += 1
        raise self.exc


def test_mm_clearinghouse_transport_error_returns_none_and_logs(caplog: pytest.LogCaptureFixture) -> None:
    http = _RaisingHttp(httpx.ConnectError(f"connect failed for {FAKE_ADDR}"))
    with caplog.at_level(logging.WARNING, logger="hl_quant.hl_mm_avellaneda_stoikov"):
        out = mm.fetch_clearinghouse_state_checked(http, FAKE_ADDR, retries=2, backoff_sec=0.0)  # type: ignore[arg-type]
    assert out is None  # unverified state -> caller halts quoting (fail-closed)
    assert http.calls == 2
    recs = [r for r in caplog.records if "mm_clearinghouse_fetch_failed" in r.getMessage()]
    assert len(recs) == 2
    assert FAKE_ADDR not in caplog.text


def test_mm_clearinghouse_invalid_json_returns_none() -> None:
    class _BadJsonHttp:
        def post(self, *_a: Any, **_k: Any) -> httpx.Response:
            return httpx.Response(200, content=b"not json")

    assert mm.fetch_clearinghouse_state_checked(_BadJsonHttp(), "0xabc", retries=1) is None  # type: ignore[arg-type]


def test_mm_universe_atomic_write_failure_is_logged(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    blocker = tmp_path / "not_a_dir"
    blocker.write_text("file", encoding="utf-8")
    target = blocker / "mm_universe.json"  # parent is a regular file -> mkdir raises OSError
    with caplog.at_level(logging.WARNING, logger="hl_quant.hl_mm_avellaneda_stoikov"):
        mm._write_mm_universe_atomic(target, {"active_universe": ["BTC"]})
    assert not target.exists()
    assert "mm_universe_atomic_write_failed" in caplog.text


# --------------------------------------------------------------------------- autopilot: config defaults


def test_autopilot_boros_sandbox_invalid_yaml_logs_and_uses_defaults(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    strategies = tmp_path / "strategies"
    strategies.mkdir()
    (strategies / "autopilot.yaml").write_text("boros_sandbox: [unclosed\n", encoding="utf-8")
    with caplog.at_level(logging.WARNING, logger="hl_quant.hl_autopilot"):
        assert ap._load_boros_sandbox_yaml_defaults(config_root=tmp_path) == (0.05, 2)
    assert "autopilot_boros_sandbox_config_load_failed" in caplog.text


# --------------------------------------------------------------------------- API: sanitize_json type probes


def test_sanitize_json_type_probes_still_fall_back_after_narrowing() -> None:
    payload = {
        "arr": np.array([1, 2]),
        "na": pd.NA,
        "f64": np.float64(1.5),
        "ts": pd.Timestamp("2026-12-11T00:00:00Z"),
        "nat": pd.NaT,
        "key_text": f"err {FAKE_KEY}",
    }
    out = sanitize_json(payload)
    assert out["arr"] == "[1 2]"
    assert out["na"] is None
    assert out["f64"] == 1.5
    assert out["ts"].startswith("2026-12-11T00:00:00")
    assert out["nat"] is None
    assert FAKE_KEY not in json.dumps(out)
