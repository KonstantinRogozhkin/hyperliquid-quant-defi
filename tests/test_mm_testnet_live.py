"""Live Testnet MM on its own sub-account: address resolution, live P&L ledger, latched halt,
vault-address adapter, runner guards, scheduler gating and the diagnostics block."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
from typer.testing import CliRunner

from hl_quant import hl_testnet_executor as ex
from hl_quant import mm_testnet_ledger as mtl
from hl_quant import scheduler as sched
from hl_quant.diagnostics.mm import build_mm_diagnostics_payload, build_mm_testnet_live_block
from scripts.analytics import run_hl_mm_testnet as testnet_cli

MASTER = "0xAbCdEf0123456789aBcDeF0123456789AbCdEf01"
SUB = "0x1111111111111111111111111111111111111111"
OTHER = "0x2222222222222222222222222222222222222222"
_MM_ENV = (
    "HL_MM_TESTNET_ACCOUNT_ADDRESS",
    "HL_MM_TESTNET_PRIVATE_KEY",
    "HL_MM_TESTNET_SUBACCOUNT",
    "HL_TESTNET_SUBACCOUNTS_JSON",
    "HL_TESTNET_ACCOUNT_ADDRESS",
    "HL_TESTNET_PRIVATE_KEY",
    "HL_ENABLE_TESTNET_EXECUTION",
    "HL_MM_TESTNET_LIVE",
)


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in _MM_ENV:
        monkeypatch.delenv(name, raising=False)


# --------------------------------------------------------------------------- address resolution


@pytest.mark.parametrize(
    ("env", "expected_addr", "reason_part"),
    [
        ({}, None, "missing"),
        ({"HL_MM_TESTNET_SUBACCOUNT": SUB}, SUB, "HL_MM_TESTNET_SUBACCOUNT"),
        ({"HL_TESTNET_SUBACCOUNTS_JSON": json.dumps({"mm_as_sleeve": SUB})}, SUB, "mm_as_sleeve"),
        (
            {"HL_MM_TESTNET_SUBACCOUNT": SUB, "HL_TESTNET_SUBACCOUNTS_JSON": json.dumps({"mm_as_sleeve": OTHER})},
            SUB,
            "HL_MM_TESTNET_SUBACCOUNT",
        ),
        ({"HL_MM_TESTNET_SUBACCOUNT": "0xnothex"}, None, "invalid"),
        ({"HL_TESTNET_SUBACCOUNTS_JSON": "{not json"}, None, "invalid"),
        ({"HL_MM_TESTNET_SUBACCOUNT": MASTER.lower(), "HL_TESTNET_ACCOUNT_ADDRESS": MASTER}, None, "equals"),
    ],
)
def test_resolve_mm_subaccount(env: dict[str, str], expected_addr: str | None, reason_part: str) -> None:
    addr, reason = mtl.resolve_mm_subaccount(env)
    assert addr == expected_addr
    assert reason_part in reason


_MM_KEY = "0x" + "22" * 32


@pytest.mark.parametrize(
    ("env", "expected", "reason_part"),
    [
        ({}, None, "missing"),
        (
            {"HL_MM_TESTNET_ACCOUNT_ADDRESS": OTHER, "HL_MM_TESTNET_PRIVATE_KEY": _MM_KEY},
            (OTHER, "HL_MM_TESTNET_PRIVATE_KEY", None),
            "own_account",
        ),
        ({"HL_MM_TESTNET_ACCOUNT_ADDRESS": OTHER}, None, "missing HL_MM_TESTNET_PRIVATE_KEY"),
        (
            {"HL_MM_TESTNET_ACCOUNT_ADDRESS": MASTER, "HL_MM_TESTNET_PRIVATE_KEY": _MM_KEY, "HL_TESTNET_ACCOUNT_ADDRESS": MASTER},
            None,
            "equals",
        ),
        ({"HL_MM_TESTNET_ACCOUNT_ADDRESS": "0x12", "HL_MM_TESTNET_PRIVATE_KEY": _MM_KEY}, None, "invalid"),
        # A dedicated wallet wins over a configured sub-account.
        (
            {
                "HL_MM_TESTNET_ACCOUNT_ADDRESS": OTHER,
                "HL_MM_TESTNET_PRIVATE_KEY": _MM_KEY,
                "HL_MM_TESTNET_SUBACCOUNT": SUB,
                "HL_TESTNET_ACCOUNT_ADDRESS": MASTER,
                "HL_TESTNET_PRIVATE_KEY": "0x" + "11" * 32,
            },
            (OTHER, "HL_MM_TESTNET_PRIVATE_KEY", None),
            "own_account",
        ),
        (
            {"HL_MM_TESTNET_SUBACCOUNT": SUB, "HL_TESTNET_ACCOUNT_ADDRESS": MASTER, "HL_TESTNET_PRIVATE_KEY": "0x" + "11" * 32},
            (SUB, "HL_TESTNET_PRIVATE_KEY", SUB),
            "sub_account",
        ),
        ({"HL_MM_TESTNET_SUBACCOUNT": SUB}, None, "needs HL_TESTNET_PRIVATE_KEY"),
    ],
)
def test_resolve_mm_testnet_account(
    env: dict[str, str], expected: tuple[str, str, str | None] | None, reason_part: str
) -> None:
    acct, reason = mtl.resolve_mm_testnet_account(env)
    assert reason_part in reason
    if expected is None:
        assert acct is None
    else:
        assert acct is not None
        assert (acct.address, acct.key_env, acct.vault_address) == expected


# --------------------------------------------------------------------------- ledger primitives


def test_net_flow_counts_external_usdc_only() -> None:
    updates = [
        {"delta": {"type": "subAccountTransfer", "usdc": "1000.0", "user": MASTER.lower(), "destination": SUB}},
        {"delta": {"type": "deposit", "usdc": "50"}},
        {"delta": {"type": "accountClassTransfer", "usdc": "300", "toPerp": True}},  # internal: ignored
        {"delta": {"type": "subAccountTransfer", "usdc": "200.0", "user": SUB, "destination": MASTER.lower()}},
        {"delta": {"type": "withdraw", "usdc": "10", "fee": "1"}},
        {"delta": {"type": "send", "token": "HYPE", "amount": "5", "user": MASTER, "destination": SUB}},
    ]
    assert mtl.net_flow_usd(updates, SUB) == pytest.approx(1000 + 50 - 200 - 11)


def test_account_equity_adds_spot_usdc() -> None:
    perp = {"marginSummary": {"accountValue": "812.5"}, "assetPositions": []}
    spot = {"balances": [{"coin": "USDC", "total": "100.0"}, {"coin": "HYPE", "total": "3"}]}
    assert mtl.account_equity_usd(perp, spot) == pytest.approx(912.5)
    assert mtl.account_equity_usd(perp, None) == pytest.approx(812.5)


def test_summarize_fills_accumulates_onto_previous() -> None:
    fills = [
        {"coin": "BTC", "px": "100000", "sz": "0.001", "fee": "0.015", "closedPnl": "0.0", "crossed": False},
        {"coin": "BTC", "px": "100010", "sz": "0.001", "fee": "0.015", "closedPnl": "0.01", "crossed": True},
    ]
    prev = {"BTC": {"fills_count": 3, "maker_fills_count": 3, "notional_usd": 300.0, "fees_usd": 0.045, "closed_pnl_usd": 0.2}}
    out = mtl.summarize_fills(fills, prev)["BTC"]
    assert out["fills_count"] == 5
    assert out["maker_fills_count"] == 4
    assert out["maker_share_pct"] == pytest.approx(80.0)
    assert out["notional_usd"] == pytest.approx(300.0 + 100.0 + 100.01)
    assert out["net_pnl_usd"] == pytest.approx(0.21 - 0.075)


# --------------------------------------------------------------------------- ledger update


class _FakeInfo:
    def __init__(self) -> None:
        self.account_value = 1000.0
        self.updates: list[dict[str, Any]] = [
            {"delta": {"type": "subAccountTransfer", "usdc": "1000", "user": MASTER.lower(), "destination": SUB}}
        ]
        self.fills: list[dict[str, Any]] = []
        self.calls: list[dict[str, Any]] = []

    def __call__(self, body: dict[str, Any]) -> Any:
        self.calls.append(body)
        assert body["user"] == SUB
        kind = body["type"]
        if kind == "clearinghouseState":
            return {"marginSummary": {"accountValue": str(self.account_value)}, "assetPositions": []}
        if kind == "spotClearinghouseState":
            return {"balances": []}
        if kind == "userNonFundingLedgerUpdates":
            return list(self.updates)
        if kind == "userAbstraction":
            return "standard"
        if kind == "userFillsByTime":
            return [f for f in self.fills if int(f["time"]) >= int(body["startTime"])]
        raise AssertionError(kind)


def _fill(tid: int, t: int, coin: str = "ETH", fee: float = 0.01, closed: float = 0.0) -> dict[str, Any]:
    return {"tid": tid, "time": t, "coin": coin, "px": "3000", "sz": "0.01", "fee": str(fee), "closedPnl": str(closed), "crossed": False}


def test_ledger_tracks_live_pnl_dedupes_fills_and_latches_halt(tmp_path: Path) -> None:
    info = _FakeInfo()
    t0 = 1_797_000_000_000
    d1 = mtl.update_mm_testnet_ledger(tmp_path, address=SUB, now_ms=t0, post=info, max_drawdown_pct=5.0)
    assert d1["equity_usd"] == pytest.approx(1000.0)
    assert d1["net_flows_usd"] == pytest.approx(1000.0)
    assert d1["pnl_usd"] == pytest.approx(0.0)
    assert d1["fills_count"] == 0
    assert d1["halted"] is False

    info.fills = [_fill(1, t0 + 10), _fill(2, t0 + 20), _fill(3, t0 + 20)]
    info.account_value = 1012.0
    d2 = mtl.update_mm_testnet_ledger(tmp_path, address=SUB, now_ms=t0 + 900_000, post=info, max_drawdown_pct=5.0)
    assert d2["pnl_usd"] == pytest.approx(12.0)
    assert d2["fills_count"] == 3
    assert d2["fills_watermark_ms"] == t0 + 20
    assert d2["fills_watermark_tids"] == ["2", "3"]

    # The next query starts at the watermark ms and returns fills 2 and 3 again: they must not double count.
    info.fills.append(_fill(4, t0 + 20))
    info.account_value = 950.0  # -62 from the +12 peak = 6.2% of $1000 net flows
    d3 = mtl.update_mm_testnet_ledger(tmp_path, address=SUB, now_ms=t0 + 1_800_000, post=info, max_drawdown_pct=5.0)
    assert d3["fills_count"] == 4
    assert d3["summaries"]["ETH"]["fills_count"] == 4
    assert d3["peak_pnl_usd"] == pytest.approx(12.0)
    assert d3["drawdown_pct"] == pytest.approx(6.2)
    assert d3["halted"] is True
    assert "drawdown" in d3["halt_reason"]

    # Latched: a recovery does not clear it, only an operator reset does.
    info.account_value = 1020.0
    d4 = mtl.update_mm_testnet_ledger(tmp_path, address=SUB, now_ms=t0 + 2_700_000, post=info, max_drawdown_pct=5.0)
    assert d4["halted"] is True
    assert mtl.is_halted(tmp_path)[0] is True
    cleared = mtl.reset_halt(tmp_path, now_ms=t0 + 2_800_000)
    assert cleared["halted"] is False
    assert mtl.is_halted(tmp_path) == (False, "")

    ticks = pd.read_parquet(tmp_path / mtl.TICKS_FILE)
    assert list(ticks["pnl_usd"]) == pytest.approx([0.0, 12.0, -50.0, 20.0])
    assert list(ticks["tick_pnl_usd"]) == pytest.approx([0.0, 12.0, -62.0, 70.0])


def test_ledger_refuses_unreadable_account(tmp_path: Path) -> None:
    def _broken(body: dict[str, Any]) -> Any:
        return {"error": "rate limited"} if body["type"] == "clearinghouseState" else []

    with pytest.raises(RuntimeError, match="clearinghouseState"):
        mtl.update_mm_testnet_ledger(tmp_path, address=SUB, now_ms=1, post=_broken)
    assert not (tmp_path / mtl.LEDGER_FILE).exists()
    with pytest.raises(ValueError):
        mtl.update_mm_testnet_ledger(tmp_path, address="0xbad", now_ms=1, post=_broken)


def test_ledger_queries_are_pinned_to_testnet() -> None:
    assert mtl.TESTNET_INFO_URL == "https://api.hyperliquid-testnet.xyz/info"


# --------------------------------------------------------------------------- adapter


_TEST_KEY = "0x" + "11" * 32


def test_sdk_adapter_trades_subaccount_via_vault_address(monkeypatch: pytest.MonkeyPatch) -> None:
    import hyperliquid.exchange as hl_exchange

    captured: dict[str, Any] = {}

    class _FakeExchange:
        def __init__(self, wallet: Any, **kwargs: Any) -> None:
            captured.update(kwargs)

    monkeypatch.setattr(hl_exchange, "Exchange", _FakeExchange)
    ad = ex.HyperliquidTestnetSDKAdapter(_TEST_KEY, MASTER, vault_address=SUB)
    assert captured["base_url"] == ex.TESTNET_API_URL
    assert captured["vault_address"] == SUB
    assert captured["account_address"] == SUB
    assert ad.vault_address == SUB.lower()

    captured.clear()
    ex.HyperliquidTestnetSDKAdapter(_TEST_KEY, MASTER)
    assert captured["vault_address"] is None
    assert captured["account_address"] == MASTER

    with pytest.raises(ValueError, match="sub-account"):
        ex.HyperliquidTestnetSDKAdapter(_TEST_KEY, MASTER, vault_address=MASTER.lower())
    with pytest.raises(ValueError, match="Invalid"):
        ex.HyperliquidTestnetSDKAdapter(_TEST_KEY, MASTER, vault_address="0x123")


# --------------------------------------------------------------------------- runner


def _live_env(monkeypatch: pytest.MonkeyPatch, *, sub: str | None = SUB) -> None:
    monkeypatch.setenv("HL_TESTNET_PRIVATE_KEY", _TEST_KEY)
    monkeypatch.setenv("HL_TESTNET_ACCOUNT_ADDRESS", MASTER)
    if sub is not None:
        monkeypatch.setenv("HL_MM_TESTNET_SUBACCOUNT", sub)
    monkeypatch.setattr(testnet_cli, "_load_dotenv", lambda *_a, **_k: None)


def test_runner_refuses_live_quoting_without_subaccount(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _live_env(monkeypatch, sub=None)
    built: list[Any] = []
    monkeypatch.setattr(ex, "HyperliquidTestnetSDKAdapter", lambda *a, **k: built.append((a, k)))
    res = CliRunner().invoke(testnet_cli.app, ["--coins", "BTC", "--execute-testnet", "--output-dir", str(tmp_path)])
    assert res.exit_code != 0
    assert "dedicated MM account" in res.output
    assert built == []


def test_runner_skips_quoting_while_halted(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _live_env(monkeypatch)
    (tmp_path / mtl.LEDGER_FILE).write_text(json.dumps({"halted": True, "halt_reason": "drawdown 6% >= 5%"}))
    built: list[Any] = []
    ledger_calls: list[dict[str, Any]] = []
    monkeypatch.setattr(ex, "HyperliquidTestnetSDKAdapter", lambda *a, **k: built.append((a, k)))

    def _fake_update(_out_dir: Path, *, address: str, now_ms: int, max_drawdown_pct: float) -> dict[str, Any]:
        ledger_calls.append({"address": address, "now_ms": now_ms, "max_drawdown_pct": max_drawdown_pct})
        return {"equity_usd": 332.27, "open_positions_count": 0, "drawdown_pct": 5.12}

    monkeypatch.setattr(mtl, "update_mm_testnet_ledger", _fake_update)
    res = CliRunner().invoke(testnet_cli.app, ["--coins", "BTC", "--execute-testnet", "--output-dir", str(tmp_path)])
    assert res.exit_code == 0, res.output
    assert json.loads(res.output.strip().splitlines()[-1]) == {
        "status": "halted",
        "halt_reason": "drawdown 6% >= 5%",
        "equity_usd": 332.27,
        "open_positions_count": 0,
        "drawdown_pct": 5.12,
    }
    assert built == []
    assert len(ledger_calls) == 1


def test_runner_quotes_on_subaccount_and_updates_live_ledger(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _live_env(monkeypatch)
    adapter_calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = []
    session_kwargs: dict[str, Any] = {}
    ledger_calls: list[dict[str, Any]] = []

    class _Adapter:
        def __init__(self, *a: Any, **k: Any) -> None:
            adapter_calls.append((a, k))

    async def _fake_session(coins: list[str], **kwargs: Any) -> dict[str, Any]:
        session_kwargs.update(kwargs, coins=coins)
        return {"summaries": {}, "fills_df": pd.DataFrame(), "quotes_df": pd.DataFrame()}

    def _fake_ledger(out_dir: Path, **kwargs: Any) -> dict[str, Any]:
        ledger_calls.append({"out_dir": out_dir, **kwargs})
        return {"equity_usd": 1000.0, "pnl_usd": 0.0, "halted": False}

    monkeypatch.setattr(ex, "HyperliquidTestnetSDKAdapter", _Adapter)
    monkeypatch.setattr(testnet_cli.mm, "run_multi_coin_mm_ws_session", _fake_session)
    monkeypatch.setattr(testnet_cli.mtl, "update_mm_testnet_ledger", _fake_ledger)
    res = CliRunner().invoke(
        testnet_cli.app,
        ["--coins", "BTC,ETH", "--execute-testnet", "--flatten-on-exit", "--output-dir", str(tmp_path), "--max-drawdown-pct", "4"],
    )
    assert res.exit_code == 0, res.output
    (args, kwargs), = adapter_calls
    assert args == (_TEST_KEY, MASTER)
    assert kwargs == {"vault_address": SUB, "require_agent_wallet": True}
    assert session_kwargs["account_address"] == SUB  # fills/open orders are read for the sub-account
    assert session_kwargs["execute_live"] is True
    assert session_kwargs["coins"] == ["BTC", "ETH"]
    (call,) = ledger_calls
    assert call["out_dir"] == tmp_path
    assert call["address"] == SUB
    assert call["max_drawdown_pct"] == pytest.approx(4.0)


def test_runner_quotes_on_dedicated_wallet_with_its_own_key(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _live_env(monkeypatch, sub=None)
    monkeypatch.setenv("HL_MM_TESTNET_ACCOUNT_ADDRESS", OTHER)
    monkeypatch.setenv("HL_MM_TESTNET_PRIVATE_KEY", _MM_KEY)
    adapter_calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = []
    session_kwargs: dict[str, Any] = {}

    class _Adapter:
        def __init__(self, *a: Any, **k: Any) -> None:
            adapter_calls.append((a, k))

    async def _fake_session(coins: list[str], **kwargs: Any) -> dict[str, Any]:
        session_kwargs.update(kwargs)
        return {"summaries": {}, "fills_df": pd.DataFrame(), "quotes_df": pd.DataFrame()}

    monkeypatch.setattr(ex, "HyperliquidTestnetSDKAdapter", _Adapter)
    monkeypatch.setattr(testnet_cli.mm, "run_multi_coin_mm_ws_session", _fake_session)
    monkeypatch.setattr(testnet_cli.mtl, "update_mm_testnet_ledger", lambda *_a, **_k: {})
    res = CliRunner().invoke(testnet_cli.app, ["--coins", "BTC", "--execute-testnet", "--output-dir", str(tmp_path)])
    assert res.exit_code == 0, res.output
    assert adapter_calls == [((_MM_KEY, OTHER), {"require_agent_wallet": True})]  # its own key, no vaultAddress, never the master key
    assert session_kwargs["account_address"] == OTHER


# --------------------------------------------------------------------------- scheduler


def test_scheduler_job_needs_execution_opt_in_and_subaccount(monkeypatch: pytest.MonkeyPatch) -> None:
    spec = {j.name: j for j in sched.build_job_specs()}["mm_testnet_live"]
    assert spec.plane == "execution"
    assert spec.readonly is False
    assert spec.ledger_lock_name == "mm_testnet_live"

    ok, reason = spec.is_enabled()
    assert ok is False and "HL_ENABLE_TESTNET_EXECUTION" in reason

    monkeypatch.setenv("HL_ENABLE_TESTNET_EXECUTION", "true")
    monkeypatch.setenv("HL_TESTNET_PRIVATE_KEY", _TEST_KEY)
    monkeypatch.setenv("HL_TESTNET_ACCOUNT_ADDRESS", MASTER)
    ok, reason = spec.is_enabled()
    assert ok is False and "HL_MM_TESTNET_SUBACCOUNT" in reason

    monkeypatch.setenv("HL_MM_TESTNET_SUBACCOUNT", MASTER)
    ok, reason = spec.is_enabled()
    assert ok is False and "equals" in reason

    monkeypatch.setenv("HL_MM_TESTNET_SUBACCOUNT", SUB)
    assert spec.is_enabled() == (True, "active")

    monkeypatch.setenv("HL_MM_TESTNET_LIVE", "false")
    assert spec.is_enabled()[0] is False
    monkeypatch.delenv("HL_MM_TESTNET_LIVE")

    # Dedicated wallet mode works without a sub-account.
    monkeypatch.delenv("HL_MM_TESTNET_SUBACCOUNT")
    monkeypatch.setenv("HL_MM_TESTNET_ACCOUNT_ADDRESS", OTHER)
    ok, reason = spec.is_enabled()
    assert ok is False and "HL_MM_TESTNET_PRIVATE_KEY" in reason  # the wallet's key is required
    assert spec.has_required_credentials()[0] is False
    monkeypatch.setenv("HL_MM_TESTNET_PRIVATE_KEY", _MM_KEY)
    assert spec.is_enabled() == (True, "active")
    assert spec.has_required_credentials() == (True, "credentials_ok")

    cmd = spec.build_command(Path("/root"), Path("/data"), False)
    assert "--execute-testnet" in cmd and "--flatten-on-exit" in cmd
    assert cmd[cmd.index("--output-dir") + 1] == "/data/paper/hl_mm_testnet_live"
    assert SUB not in cmd and _TEST_KEY not in cmd  # address/key reach the runner via env only


# --------------------------------------------------------------------------- diagnostics


def test_diagnostics_exposes_live_block_without_addresses(tmp_path: Path) -> None:
    assert build_mm_testnet_live_block(tmp_path) is None
    assert build_mm_diagnostics_payload(tmp_path)["testnet_live"] is None

    info = _FakeInfo()
    info.fills = [_fill(1, 10, coin="BTC", closed=0.5)]
    info.account_value = 1003.0
    live_dir = tmp_path / "hl_mm_testnet_live"
    mtl.update_mm_testnet_ledger(live_dir, address=SUB, now_ms=1_797_000_000_000, post=info)
    block = build_mm_diagnostics_payload(tmp_path)["testnet_live"]
    assert block["pnl_usd"] == pytest.approx(3.0)
    assert block["coins"]["BTC"]["fills_count"] == 1
    assert block["halted"] is False
    text = json.dumps(block).lower()
    assert SUB.lower() not in text and MASTER.lower() not in text
