"""Offline golden scenarios for the heavy CLI scripts whose logic lives in ``hl_quant.apps``.

Each scenario drives the real Typer CLI (loaded from its path, as the scheduler runs it) against
offline fixtures and renders everything it produced: exit code, stdout, stderr, the calls that
reached the patched market-data / tick seams, and every file left under the scenario root.

Fakes are installed only on ``hl_quant`` modules (``hl_testnet_executor``, ``hl_testnet_risk``,
``hl_post_trade_attribution``, ``hl_mm_avellaneda_stoikov``, ``hl_microstructure``, ...), on
``httpx.Client`` (a ``MockTransport`` that answers fixed payloads and refuses everything else) and
on the wall clock, never on names inside the scripts. The scenarios therefore survive moving the
script bodies into ``src/hl_quant/apps/``: a snapshot that changes means behaviour changed.

Regenerate only for an intentional behaviour change::

    SCRIPT_APPS_GOLDEN_UPDATE=1 .venv/bin/pytest -q -n 0 tests/invariants/test_script_apps_golden.py
"""

from __future__ import annotations

from collections.abc import Callable
import importlib.util
import itertools
import json
import os
from pathlib import Path
import re
import sqlite3
import sys
import time
from types import ModuleType
from typing import Any

import httpx
import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from hl_quant import hl_microstructure as ms
from hl_quant import hl_mm_avellaneda_stoikov as mm
from hl_quant import hl_post_trade_attribution as pta
from hl_quant import hl_testnet_executor as ex
from hl_quant import hl_testnet_risk as risk
from hl_quant.market_data_bus import MarketDataBus, SharedMarketSnapshotStore, default_market_snapshot_path
from tests.invariants.carry_golden import first_mismatch, to_jsonable, without_state_format

REPO_ROOT = Path(__file__).resolve().parents[2]
GOLDEN_DIR = REPO_ROOT / "tests" / "fixtures" / "script_apps_golden"
ROOT_TOKEN = "<ROOT>"
VOLATILE = "<VOLATILE>"

SCRIPTS: dict[str, str] = {
    "testnet_executor": "scripts/analytics/run_hl_testnet_executor.py",
    "low_latency_runner": "scripts/ops/run_hl_low_latency_runner.py",
    "mm_paper_tick": "scripts/analytics/run_hl_mm_paper_tick.py",
    "mm_calibration": "scripts/analytics/run_hl_mm_calibration.py",
    "micro_alpha_paper_tick": "scripts/analytics/run_hl_micro_alpha_paper_tick.py",
}

# Wall-clock / perf-counter readings and random ids: kept as keys, values masked.
_VOLATILE_KEYS = frozenset(
    {
        "cycle_latency_us",
        "signal_to_ack_ms",
        "signal_to_ack_latencies_ms",
        "signal_to_ack_ms_p50",
        "signal_to_ack_ms_p95",
        "signal_to_ack_ms_p99",
        "signal_to_ack_ms_max",
        "latency_ms",
        "latency_us",
        "elapsed_ms",
        "elapsed_s",
        "duration_ms",
    }
)
_KEEP_HL_ENV = frozenset({"HL_DISABLE_DOTENV", "HL_TESTNET_LIQUIDITY_CTX_SOURCE"})
_FAKE_ADDRESS = "0x" + "0" * 36 + "dead"
_FAKE_KEY = "test-only-not-a-key"

Scenario = Callable[[Path, pytest.MonkeyPatch], dict[str, Any]]


# --------------------------------------------------------------------------- harness


def load_script(key: str) -> ModuleType:
    path = REPO_ROOT / SCRIPTS[key]
    name = f"script_apps_golden_{key}_{next(_SEQ)}"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


_SEQ = itertools.count()


def freeze(mp: pytest.MonkeyPatch, now_ms: int, env: dict[str, str] | None = None) -> None:
    """Pin ``time.time``, disable ``time.sleep`` and reset ``HL_*`` env to the scenario's values."""
    for k in [k for k in os.environ if k.startswith("HL_") and k not in _KEEP_HL_ENV]:
        mp.delenv(k)
    for k, v in (env or {}).items():
        mp.setenv(k, v)
    mp.setattr(time, "time", lambda: now_ms / 1000.0)
    mp.setattr(time, "sleep", lambda _s: None)


def offline_http(mp: pytest.MonkeyPatch, routes: Callable[[httpx.Request], Any] | None = None) -> list[str]:
    """Route every ``httpx.Client`` through a ``MockTransport``; unknown requests get HTTP 503."""
    seen: list[str] = []
    real_client = httpx.Client

    def handler(request: httpx.Request) -> httpx.Response:
        body = request.content.decode("utf-8") if request.content else ""
        seen.append(f"{request.method} {request.url.host}{request.url.path} {body}".strip())
        payload = routes(request) if routes is not None else None
        if payload is None:
            return httpx.Response(503, json={"error": "offline"})
        return httpx.Response(200, json=payload)

    class OfflineClient(real_client):  # type: ignore[misc, valid-type]
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            kwargs["transport"] = httpx.MockTransport(handler)
            super().__init__(*args, **kwargs)

    mp.setattr(httpx, "Client", OfflineClient)
    return seen


def invoke(mod: ModuleType, args: list[str]) -> dict[str, Any]:
    res = CliRunner().invoke(mod.app, args)
    out: dict[str, Any] = {"exit_code": res.exit_code}
    try:
        out["stdout"] = json.loads(res.stdout)
    except ValueError:
        out["stdout"] = res.stdout
    # Rich usage-error panels wrap at the terminal width and are colored on CI (FORCE_COLOR / GITHUB_ACTIONS):
    # keep the words, drop ANSI escapes and the box layout.
    plain = re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", res.stderr)
    out["stderr"] = " ".join(re.sub(r"[\u2500-\u257f]", " ", plain).split())
    if res.exception is not None and not isinstance(res.exception, SystemExit):
        out["exception"] = f"{type(res.exception).__name__}: {res.exception}"
    return out


def _sqlite_counts(path: Path) -> dict[str, int]:
    con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    try:
        tables = [r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name")]
        return {t: int(con.execute(f'SELECT COUNT(*) FROM "{t}"').fetchone()[0]) for t in tables}
    finally:
        con.close()


def snapshot_files(root: Path) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        rel = path.relative_to(root).as_posix()
        if rel.endswith(("-wal", "-shm", ".lock")) or "/." in f"/{rel}" or rel.endswith(".tmp"):
            continue
        if path.suffix == ".sqlite3":
            out[rel] = {"sqlite_rows": _sqlite_counts(path)}
        elif path.suffix == ".parquet":
            df = pd.read_parquet(path)
            out[rel] = {
                "dtypes": {str(c): str(t) for c, t in df.dtypes.items()},
                "rows": json.loads(df.to_json(orient="values", double_precision=15, default_handler=str)),
            }
        elif path.suffix == ".json":
            try:
                doc = json.loads(path.read_text(encoding="utf-8"))
                out[rel] = {"json": without_state_format(doc) if path.name == "state.json" else doc}
            except json.JSONDecodeError:
                out[rel] = path.read_text(encoding="utf-8", errors="replace")
        elif path.suffix == ".jsonl":
            out[rel] = {"jsonl": [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]}
        else:
            out[rel] = path.read_text(encoding="utf-8", errors="replace")
    return out


def _scrub(value: Any, roots: tuple[str, ...]) -> Any:
    if isinstance(value, str):
        for r in roots:
            value = value.replace(r, ROOT_TOKEN)
        return value
    if isinstance(value, dict):
        return {str(k): (VOLATILE if k in _VOLATILE_KEYS else _scrub(v, roots)) for k, v in value.items()}
    if isinstance(value, list):
        return [_scrub(v, roots) for v in value]
    return value


def render(payload: dict[str, Any], root: Path) -> str:
    roots = tuple(sorted({str(root.resolve()), str(root)}, key=len, reverse=True))
    data = _scrub(to_jsonable(payload), roots)
    return json.dumps(data, indent=1, sort_keys=True, default=str) + "\n"


def run_scenario(name: str, root: Path, mp: pytest.MonkeyPatch) -> str:
    root.mkdir(parents=True, exist_ok=True)
    payload = SCENARIOS[name](root, mp)
    payload["files"] = snapshot_files(root)
    return render(payload, root)


def compare(expected_text: str, actual_text: str) -> str | None:
    """``None`` when equal: byte-for-byte, else structurally with numbers within ``carry_golden.REL_TOL``."""
    if expected_text == actual_text:
        return None
    return first_mismatch(json.loads(expected_text), json.loads(actual_text))


# --------------------------------------------------------------------------- testnet executor

_EXEC_NOW = 1_796_000_000_000


def _exec_market(
    mp: pytest.MonkeyPatch,
    *,
    accounts: list[ex.AccountSnapshot] | None,
    calls: list[Any],
    net_flow_usd: float = 10_000.0,
) -> None:
    meta = {
        "BTC": ex.AssetSpec("BTC", sz_decimals=5, max_leverage=40),
        "ETH": ex.AssetSpec("ETH", sz_decimals=4, max_leverage=25),
        "SOL": ex.AssetSpec("SOL", sz_decimals=2, max_leverage=20),
        "THIN": ex.AssetSpec("THIN", sz_decimals=1, max_leverage=5),
        "ISO": ex.AssetSpec("ISO", sz_decimals=1, max_leverage=3, only_isolated=True),
    }
    tops = {
        "BTC": (99_990.0, 100_010.0, _EXEC_NOW),
        "ETH": (2_499.8, 2_500.2, _EXEC_NOW),
        "SOL": (149.98, 150.02, _EXEC_NOW),
        "THIN": (10.0, 10.005, _EXEC_NOW),
    }
    depth = {
        "BTC": (500_000.0, 500_000.0),
        "ETH": (500_000.0, 500_000.0),
        "SOL": (300_000.0, 300_000.0),
        "THIN": (50_000.0, 50_000.0),
    }
    ctxs = {
        "BTC": risk.AssetCtx(100_000.0, 100_000.0, 10.0, 1.0, 500_000_000.0, 100_000_000.0),
        "ETH": risk.AssetCtx(2_500.0, 2_500.0, 10.0, 1.0, 300_000_000.0, 80_000_000.0),
        "SOL": risk.AssetCtx(150.0, 150.0, 8.0, 0.5, 200_000_000.0, 60_000_000.0),
        "THIN": risk.AssetCtx(10.0, 10.0, 10.0, 1.0, 1_000_000.0, 200_000.0),
    }
    mp.setattr(ex, "fetch_testnet_meta", lambda _c: (calls.append("fetch_testnet_meta"), meta)[1])

    def _tops(_c: Any, coins: Any, open_orders: Any = None) -> Any:
        calls.append(["fetch_testnet_book_tops_and_depth", sorted(coins)])
        return {c: tops[c] for c in coins if c in tops}, {c: depth[c] for c in coins if c in depth}

    mp.setattr(ex, "fetch_testnet_book_tops_and_depth", _tops)
    mp.setattr(ex, "fetch_testnet_book_tops", lambda _c, coins: {c: tops[c] for c in coins if c in tops})
    mp.setattr(risk, "fetch_testnet_asset_ctxs", lambda _c: (calls.append("fetch_testnet_asset_ctxs"), ctxs)[1])
    mp.setattr(risk, "fetch_mainnet_asset_ctxs", lambda _c: (calls.append("fetch_mainnet_asset_ctxs"), ctxs)[1])
    mp.setattr(ex, "fetch_testnet_funding_apr", lambda _c: {"BTC": 10.0, "ETH": 10.0, "SOL": 8.0, "THIN": 10.0})
    mp.setattr(pta, "fetch_all_user_ledger_updates", lambda _c, _a: (calls.append("fetch_all_user_ledger_updates"), [])[1])
    mp.setattr(pta, "net_external_usdc_flow_usd", lambda _l, _a: net_flow_usd)
    if accounts:
        seq = iter(accounts)
        last = accounts[-1]

        def _account(_c: Any, _a: Any) -> ex.AccountSnapshot:
            calls.append("fetch_testnet_account")
            return next(seq, last)

        mp.setattr(ex, "fetch_testnet_account", _account)


def _exec_paths(root: Path) -> list[str]:
    return [
        "--hwm-state",
        str(root / "hwm.json"),
        "--mm-audit-log",
        str(root / "mm" / "mm_audit.jsonl"),
        "--onchain-events-json",
        str(root / "onchain.json"),
    ]


def _write_json(path: Path, doc: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc), encoding="utf-8")
    return path


def _stat_arb_state(root: Path, notional: float) -> Path:
    return _write_json(
        root / "hl_stat_arb_paper" / "state.json",
        {
            "equity_usd": 100_000.0,
            "positions": {
                "THIN/BTC": {"coin_a": "THIN", "coin_b": "BTC", "sign_a": 1.0, "notional_a_usd": notional, "notional_b_usd": notional},
                "SOL/ETH": {"coin_a": "SOL", "coin_b": "ETH", "sign_a": -1.0, "notional_a_usd": 4_000.0, "notional_b_usd": 4_000.0},
            },
        },
    )


def _acct(**kw: Any) -> ex.AccountSnapshot:
    base: dict[str, Any] = {
        "equity_usd": 10_000.0,
        "free_margin_usd": 9_000.0,
        "positions_sz": {},
        "open_orders": [],
        "observed_at_ms": _EXEC_NOW,
    }
    base.update(kw)
    return ex.AccountSnapshot(**base)


def exec_stat_arb_dry_run(root: Path, mp: pytest.MonkeyPatch) -> dict[str, Any]:
    calls: list[Any] = []
    freeze(mp, _EXEC_NOW, {"HL_DATA_ROOT": str(root), "HL_TESTNET_ACCOUNT_ADDRESS": _FAKE_ADDRESS})
    _exec_market(
        mp,
        accounts=[_acct(positions_sz={"THIN": 20.0, "BTC": -0.002}, position_notional_usd={"THIN": 200.0, "BTC": -200.0})],
        calls=calls,
    )
    offline_http(mp)
    _write_json(root / "onchain.json", {"ts_ms": _EXEC_NOW, "h6_events": [{"coin": "SOL", "alert": False, "stress_type": "NONE"}]})
    sa = _stat_arb_state(root, 5_000.0)
    cli = invoke(
        load_script("testnet_executor"),
        ["--signal-source", "stat_arb", "--stat-arb-state-json", str(sa), "--allow-coins", "*", *_exec_paths(root)],
    )
    return {"cli": cli, "calls": calls}


def exec_composite_no_core(root: Path, mp: pytest.MonkeyPatch) -> dict[str, Any]:
    calls: list[Any] = []
    freeze(mp, _EXEC_NOW, {"HL_DATA_ROOT": str(root), "HL_TESTNET_ACCOUNT_ADDRESS": _FAKE_ADDRESS})
    _exec_market(
        mp,
        accounts=[_acct(positions_sz={"THIN": 10.0, "BTC": -0.001, "ISO": 5.0}, position_notional_usd={"THIN": 100.0, "BTC": -100.0, "ISO": 50.0})],
        calls=calls,
    )
    offline_http(mp)
    _write_json(root / "onchain.json", {"ts_ms": _EXEC_NOW, "h6_events": [{"coin": "THIN", "alert": True}]})
    _write_json(root / "mm" / "mm_audit.jsonl", {})
    sp = _write_json(
        root / "hl_spot_perp_paper" / "state.json",
        {"equity_usd": 100_000.0, "positions": {"ETH": {"base_symbol": "ETH", "direction": "forward", "perp_notional_usd": 10_000.0}}},
    )
    sa = _stat_arb_state(root, 5_000.0)
    cli = invoke(
        load_script("testnet_executor"),
        [
            "--signal-source",
            "spot_perp+stat_arb",
            "--spot-perp-state-json",
            str(sp),
            "--stat-arb-state-json",
            str(sa),
            "--allow-coins",
            "*",
            "--mm-coins",
            "SOL",
            "--max-active-coins",
            "3",
            "--no-use-execution-core",
            *_exec_paths(root),
        ],
    )
    return {"cli": cli, "calls": calls}


def exec_targets_simulated(root: Path, mp: pytest.MonkeyPatch) -> dict[str, Any]:
    calls: list[Any] = []
    freeze(mp, _EXEC_NOW, {"HL_DATA_ROOT": str(root), "HL_TESTNET_MAX_CHILD_USD": "250"})
    _exec_market(mp, accounts=None, calls=calls)
    offline_http(mp)
    cli = invoke(
        load_script("testnet_executor"),
        ["--targets", "BTC=0.10,ETH=-0.08,ISO=0.02,NOPE=0.01", "--simulated-equity-usd", "20000", *_exec_paths(root)],
    )
    return {"cli": cli, "calls": calls}


def exec_watchdog(root: Path, mp: pytest.MonkeyPatch) -> dict[str, Any]:
    calls: list[Any] = []
    freeze(mp, _EXEC_NOW, {"HL_DATA_ROOT": str(root), "HL_TESTNET_ACCOUNT_ADDRESS": _FAKE_ADDRESS})
    _exec_market(
        mp,
        accounts=[
            _acct(
                positions_sz={"ETH": 0.4, "SOL": 2.0},
                position_notional_usd={"ETH": 1_000.0, "SOL": 300.0},
                position_entry_px={"ETH": 3_750.0, "SOL": 150.0},
                position_unrealized_pnl_usd={"ETH": -500.0, "SOL": 0.0},
            )
        ],
        calls=calls,
    )
    offline_http(mp)
    cli = invoke(
        load_script("testnet_executor"),
        ["--targets", "ETH=0.05,SOL=-0.05", "--watchdog-only", *_exec_paths(root)],
    )
    return {"cli": cli, "calls": calls}


class _FakeLiveAdapter(ex.DryRunAdapter):
    """Testnet-live stand-in: records every venue call, never touches the network."""

    log: list[Any] = []

    def __init__(self, _pk: str, _addr: str, **_kw: Any) -> None:
        super().__init__()
        self.api_url = ex.TESTNET_API_URL

    def place_alo_order(self, order: ex.PlannedOrder) -> dict[str, Any]:
        self.log.append(["place_alo_order", order.coin, order.side, order.sz, order.limit_px, order.reduce_only])
        return super().place_alo_order(order)

    def place_bulk_alo_orders(self, orders: list[ex.PlannedOrder]) -> list[dict[str, Any]]:
        self.log.append(["place_bulk_alo_orders", [[o.coin, o.side, o.sz, o.limit_px, o.reduce_only] for o in orders]])
        return super().place_bulk_alo_orders(orders)

    def cancel_all_open_orders(self, open_orders: list[dict[str, Any]], *, fast: bool = False) -> list[dict[str, Any]]:
        self.log.append(["cancel_all_open_orders", len(open_orders), fast])
        return super().cancel_all_open_orders(open_orders, fast=fast)

    def set_leverage(self, coin: str, leverage: int, *, is_cross: bool) -> dict[str, Any]:
        self.log.append(["set_leverage", coin, leverage, is_cross])
        return super().set_leverage(coin, leverage, is_cross=is_cross)

    def schedule_cancel(self, trigger_time_ms: int | None) -> dict[str, Any]:
        self.log.append(["schedule_cancel", trigger_time_ms])
        return super().schedule_cancel(trigger_time_ms)

    def transfer_spot_usdc_to_perps(
        self,
        amount_usd: float,
        *,
        available_spot_usdc_usd: float | None = None,
        spot_buffer_usd: float = ex.DEFAULT_SPOT_USDC_BUFFER_USD,
    ) -> dict[str, Any]:
        self.log.append(["transfer_spot_usdc_to_perps", round(amount_usd, 2), available_spot_usdc_usd, spot_buffer_usd])
        return {
            "mode": "testnet_live",
            "action": "usdClassTransfer",
            "to_perp": True,
            "testnet_url": ex.TESTNET_API_URL,
            "amount_usd": round(amount_usd, 2),
            "available_spot_usdc_usd": available_spot_usdc_usd,
            "spot_buffer_usd": spot_buffer_usd,
            "status": "ok",
            "transferred": True,
        }


def exec_live_transfer_and_legs(root: Path, mp: pytest.MonkeyPatch) -> dict[str, Any]:
    calls: list[Any] = []
    freeze(
        mp,
        _EXEC_NOW,
        {
            "HL_DATA_ROOT": str(root),
            "HL_TESTNET_ACCOUNT_ADDRESS": _FAKE_ADDRESS,
            "HL_TESTNET_PRIVATE_KEY": _FAKE_KEY,
            "HL_ENABLE_TESTNET_EXECUTION": "true",
        },
    )
    starved = _acct(
        equity_usd=937.56,
        free_margin_usd=0.0,
        perps_equity_usd=10.0,
        is_unified=False,
        spot_usdc_usd=927.56,
        spot_usdc_hold_usd=0.0,
    )
    funded = _acct(
        equity_usd=937.56,
        free_margin_usd=927.56,
        perps_equity_usd=927.56,
        is_unified=False,
        spot_usdc_usd=10.0,
        spot_usdc_hold_usd=0.0,
    )
    _exec_market(mp, accounts=[starved, funded], calls=calls, net_flow_usd=930.0)
    offline_http(mp)
    _FakeLiveAdapter.log = []
    mp.setattr(ex, "HyperliquidTestnetSDKAdapter", _FakeLiveAdapter)

    def _reconcile(*a: Any, **kw: Any) -> dict[str, Any]:
        # The adapter must be the ledger-tracked one: an order sent past the ledger halts entries on the next boot.
        calls.append(["reconcile_unhedged_leg_imbalance", type(a[0]).__name__, sorted(k for k in kw if not k.startswith("fetch_"))])
        return {"status": "balanced", "actions": []}

    mp.setattr(ex, "reconcile_unhedged_leg_imbalance", _reconcile)
    cli = invoke(
        load_script("testnet_executor"),
        [
            "--targets",
            "BTC=0.05,ETH=-0.05",
            "--execute-testnet",
            "--auto-transfer-spot-usdc",
            "--audit-log",
            str(root / "audit" / "hl_testnet_audit.jsonl"),
            *_exec_paths(root),
        ],
    )
    return {"cli": cli, "calls": calls, "adapter": _FakeLiveAdapter.log}


def exec_live_missing_keys(root: Path, mp: pytest.MonkeyPatch) -> dict[str, Any]:
    calls: list[Any] = []
    freeze(mp, _EXEC_NOW, {"HL_DATA_ROOT": str(root), "HL_TESTNET_ACCOUNT_ADDRESS": _FAKE_ADDRESS})
    _exec_market(mp, accounts=[_acct()], calls=calls)
    offline_http(mp)
    cli = invoke(load_script("testnet_executor"), ["--targets", "BTC=0.05,ETH=-0.05", "--execute-testnet", *_exec_paths(root)])
    return {"cli": cli, "calls": calls}


# --------------------------------------------------------------------------- low-latency runner

_LL_NOW = 1_796_000_100_000


def _publish_snapshot(data_root: Path, ts_ms: int) -> None:
    store = SharedMarketSnapshotStore(default_market_snapshot_path(data_root))
    bus = MarketDataBus(snapshot_store=store, max_stale_ms=10_000)
    bus.ws_connected = True
    for coin, bid, ask in (("ETH", 3000.0, 3000.9), ("SOL", 150.0, 150.09), ("xyz:NVDA", 140.0, 140.14)):
        bus.ingest_ws_message(
            {
                "channel": "l2Book",
                "data": {
                    "coin": coin,
                    "time": ts_ms,
                    "levels": [
                        [{"px": str(bid), "sz": "50.0"}, {"px": str(round(bid * 0.999, 4)), "sz": "200.0"}],
                        [{"px": str(ask), "sz": "50.0"}, {"px": str(round(ask * 1.001, 4)), "sz": "200.0"}],
                    ],
                },
            },
            now_ms=ts_ms,
        )
    assert bus.flush_to_store(now_ms=ts_ms) is not None


def _ll_seed(root: Path) -> Path:
    data_root = root / "paper"
    data_root.mkdir(parents=True, exist_ok=True)
    _write_json(data_root / "hl_mm_universe.json", {"active_coins": ["xyz:NVDA", "SOL", "AVAX"]})
    _publish_snapshot(data_root, _LL_NOW - 200)
    return data_root


def ll_once_shadow(root: Path, mp: pytest.MonkeyPatch) -> dict[str, Any]:
    freeze(mp, _LL_NOW)
    offline_http(mp)
    data_root = _ll_seed(root)
    cli = invoke(
        load_script("low_latency_runner"),
        ["--data-root", str(data_root), "--coins", "xyz:NVDA,SOL", "--once", "--record-shadow-ledger"],
    )
    return {"cli": cli}


def ll_once_paper(root: Path, mp: pytest.MonkeyPatch) -> dict[str, Any]:
    freeze(mp, _LL_NOW, {"HL_MM_MIN_BOOK_SPREAD_BPS": "1.5"})
    offline_http(mp)
    data_root = _ll_seed(root)
    cli = invoke(
        load_script("low_latency_runner"),
        ["--data-root", str(data_root), "--coins", "xyz:NVDA", "--no-dry-run", "--execute-paper", "--once"],
    )
    return {"cli": cli}


def ll_refusals(root: Path, mp: pytest.MonkeyPatch) -> dict[str, Any]:
    freeze(mp, _LL_NOW)
    offline_http(mp)
    data_root = _ll_seed(root)
    mod = load_script("low_latency_runner")
    out = {
        "no_opt_in": invoke(mod, ["--data-root", str(data_root), "--no-dry-run", "--once"]),
        "testnet_without_enable": invoke(mod, ["--data-root", str(data_root), "--no-dry-run", "--execute-testnet", "--once"]),
        "both_modes": invoke(mod, ["--data-root", str(data_root), "--no-dry-run", "--execute-paper", "--execute-testnet", "--once"]),
    }
    mp.setenv("HL_ENABLE_TESTNET_EXECUTION", "true")
    out["testnet_without_keys"] = invoke(mod, ["--data-root", str(data_root), "--no-dry-run", "--execute-testnet", "--once"])
    return {"cli": out}


def ll_no_snapshot(root: Path, mp: pytest.MonkeyPatch) -> dict[str, Any]:
    freeze(mp, _LL_NOW)
    offline_http(mp)
    data_root = root / "paper"
    data_root.mkdir(parents=True)
    cli = invoke(load_script("low_latency_runner"), ["--data-root", str(data_root), "--once"])
    return {"cli": cli}


# --------------------------------------------------------------------------- MM paper tick

_MM_NOW = 1_796_000_200_000


def _mm_routes(request: httpx.Request) -> Any:
    host = request.url.host
    if host == "fapi.binance.com":
        return [
            {"symbol": "BTCUSDT", "bidPrice": "99990", "askPrice": "100010"},
            {"symbol": "ETHUSDT", "bidPrice": "2499.5", "askPrice": "2500.5"},
        ]
    if host == "api.hyperliquid.xyz":
        body = json.loads(request.content or b"{}")
        if body.get("type") == "metaAndAssetCtxs":
            return [{"universe": [{"name": "BTC"}, {"name": "ETH"}]}, [{"funding": "0.0000125"}, {"funding": "-0.00001"}]]
        if body.get("type") == "l2Book":
            return {
                "coin": body.get("coin"),
                "time": _MM_NOW,
                "levels": [[{"px": "100.0", "sz": "10", "n": 1}], [{"px": "100.1", "sz": "12", "n": 1}]],
            }
    return None


def _hip3_market(full: str, dex: str, base: str, mark: float, vol: float, growth: bool) -> Any:
    from types import SimpleNamespace

    return SimpleNamespace(
        full_symbol=full,
        dex=dex,
        base_symbol=base,
        mark_px=mark,
        day_vol_usd=vol,
        funding_apr_pct=12.5,
        est_maker_fee_bps=0.3 if growth else 1.5,
        growth_mode=growth,
        deployer_fee_scale=1.0,
    )


def _mm_recorders(mp: pytest.MonkeyPatch, calls: list[Any]) -> None:
    def _tick(data_root: Path, **kw: Any) -> dict[str, Any]:
        calls.append(["run_mm_paper_queue_tick", {k: v for k, v in kw.items() if k != "client"}])
        return {"equity_usd": 10_012.5, "summaries": {c: {} for c in kw.get("coins") or ()}}

    async def _ws_loop(data_root: Path, **kw: Any) -> dict[str, Any]:
        calls.append(
            ["run_mm_paper_ws_loop", {k: (callable(v) if k.endswith("refresher") else v) for k, v in kw.items() if k not in {"lead_lag_guard", "stop_event"}}]
        )
        return {"equity_usd": 9_990.0, "summaries": {c: {} for c in kw.get("coins") or ()}}

    mp.setattr(mm, "run_mm_paper_queue_tick", _tick)
    mp.setattr(mm, "run_mm_paper_ws_loop", _ws_loop)
    mp.setattr(mm, "fetch_deribit_btc_dvol", lambda _c: (calls.append("fetch_deribit_btc_dvol"), (55.0, 1.1))[1])


def _mm_seed(root: Path, coins: tuple[str, ...]) -> None:
    _write_json(
        root / "hl_mm_calibration" / "calibration.json",
        {
            c: {
                "observed_at_ms": _MM_NOW - 600_000,
                "l2_ticks": 400,
                "implied_min_half_spread_bps": 1.4,
                "empirical_sigma_1s_bps": 0.6,
                "median_book_spread_bps": 6.0,
                "maker_fee_bps": 0.3 if ":" in c else 1.5,
                "calibration_ok": True,
                "toxic_at_calibration": False,
            }
            for c in coins
        },
    )
    _write_json(
        root / "hl_liq_funding" / "latest.json",
        {
            "observed_at_ms": _MM_NOW - 10 * 60_000,
            "clusters": [
                {"coin": "BTC", "cascade_bias": "downside_cascade", "nearest_long_dist_pct": 2.0},
                {"coin": "xyz:NVDA", "liq_cascade_bias": 0.4},
            ]
        },
    )


def mm_explicit_burst(root: Path, mp: pytest.MonkeyPatch) -> dict[str, Any]:
    calls: list[Any] = []
    freeze(mp, _MM_NOW)
    http = offline_http(mp, _mm_routes)
    _mm_recorders(mp, calls)
    _mm_seed(root, ("BTC", "ETH"))
    cli = invoke(
        load_script("mm_paper_tick"),
        [
            "--data-root",
            str(root),
            "--coins",
            "BTC,ETH",
            "--allow-uncalibrated",
            "--no-bootstrap-missing-calibration",
            "--refresh-cycles",
            "3",
            "--gamma",
            "0.05",
            "--fast-scratch-age-sec",
            "30",
            "--max-quote-age-sec",
            "0.2",
        ],
    )
    return {"cli": cli, "calls": calls, "http": http}


def mm_auto_hip3_ws(root: Path, mp: pytest.MonkeyPatch) -> dict[str, Any]:
    from hl_quant import hl_hip3_builder_arb as h3

    calls: list[Any] = []
    freeze(mp, _MM_NOW)
    http = offline_http(mp, _mm_routes)
    _mm_recorders(mp, calls)
    _mm_seed(root, ("xyz:NVDA", "km:NVDA"))
    markets = [
        _hip3_market("xyz:NVDA", "xyz", "NVDA", 140.0, 5e6, True),
        _hip3_market("km:NVDA", "km", "NVDA", 140.2, 9e6, True),
        _hip3_market("flx:TSLA", "flx", "TSLA", 250.0, 2e6, False),
    ]

    def _fetch(_c: Any, **kw: Any) -> Any:
        calls.append(["fetch_hip3_builders_and_markets", sorted(kw)])
        return [], markets

    def _discover(_c: Any, **kw: Any) -> tuple[str, ...]:
        calls.append(["discover_mm_target_coins", kw])
        return ("xyz:NVDA", "km:NVDA", "flx:TSLA")

    mp.setattr(h3, "fetch_hip3_builders_and_markets", _fetch)
    mp.setattr(mm, "discover_mm_target_coins", _discover)
    cli = invoke(
        load_script("mm_paper_tick"),
        ["--data-root", str(root), "--persistent-ws", "--ws-duration-sec", "5", "--no-bootstrap-missing-calibration", "--no-mm-v31-hip3-growth"],
    )
    return {"cli": cli, "calls": calls, "http": http}


def mm_auto_idle(root: Path, mp: pytest.MonkeyPatch) -> dict[str, Any]:
    from hl_quant import hl_hip3_builder_arb as h3

    calls: list[Any] = []
    freeze(mp, _MM_NOW)
    http = offline_http(mp, _mm_routes)
    _mm_recorders(mp, calls)
    _write_json(root / "hl_mm_paper_queue" / "summary.json", {"equity_usd": 10_050.0, "summaries": {}})
    mp.setattr(h3, "fetch_hip3_builders_and_markets", lambda _c, **_kw: ([], []))
    mp.setattr(mm, "discover_mm_target_coins", lambda _c, **_kw: ())
    cli = invoke(load_script("mm_paper_tick"), ["--data-root", str(root), "--no-bootstrap-missing-calibration"])
    return {"cli": cli, "calls": calls, "http": http}


# --------------------------------------------------------------------------- MM calibration

_CAL_T0 = 1_796_000_000_000


def _synthetic_ticks(coin: str, *, base_px: float, n_ticks: int = 120, seed: int = 42) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Causal synthetic L2 + trades (same recipe as ``tests/test_audit_0ded5a8_mm_testnet.py``)."""
    rng = np.random.default_rng(seed)
    ts = _CAL_T0 + np.arange(n_ticks, dtype=np.int64) * 1_000
    imb = np.clip(np.sin(np.linspace(0.0, 6.0 * np.pi, n_ticks)) * 0.75 + rng.normal(0.0, 0.05, n_ticks), -0.95, 0.95)
    mids = np.empty(n_ticks, dtype=np.float64)
    mids[0] = base_px
    for i in range(1, n_ticks):
        mids[i] = mids[i - 1] * (1.0 + (1.8 * imb[i - 1] + float(rng.normal(0.0, 0.15))) / 10_000.0)
    half = mids * (3.5 / 10_000.0)
    l2 = pd.DataFrame(
        {
            "coin": coin,
            "book_time_ms": ts,
            "recv_ms": ts + 10,
            "best_bid": mids - half,
            "best_ask": mids + half,
            "mid": mids,
            "spread_bps": 7.0,
            "bid_sz1": np.where(imb >= 0.0, 10.0 * (1.0 + imb), 10.0 * (1.0 - abs(imb) * 0.7)),
            "ask_sz1": np.where(imb >= 0.0, 10.0 * (1.0 - imb * 0.7), 10.0 * (1.0 + abs(imb))),
            "imbalance5": imb,
        }
    )
    rows = []
    for i in range(2, n_ticks, 2):
        side = "B" if imb[i - 1] > 0 else "A"
        px = float(mids[i] + (half[i] if side == "B" else -half[i]))
        rows.append({"coin": coin, "trade_time_ms": int(ts[i]) + 200, "recv_ms": int(ts[i]) + 210, "px": px, "sz": 1.0 + (i % 5), "side": side})
    return l2, pd.DataFrame(rows)


def _cal_capture(capture_dir: Path, coins: dict[str, float]) -> dict[str, Any]:
    capture_dir.mkdir(parents=True, exist_ok=True)
    frames = [_synthetic_ticks(c, base_px=px, seed=7 + i) for i, (c, px) in enumerate(coins.items())]
    pd.concat([f[0] for f in frames], ignore_index=True).to_parquet(capture_dir / "l2_ticks.parquet", index=False)
    pd.concat([f[1] for f in frames], ignore_index=True).to_parquet(capture_dir / "trades.parquet", index=False)
    return {"coins": list(coins), "l2_rows": sum(len(f[0]) for f in frames), "trade_rows": sum(len(f[1]) for f in frames)}


def cal_reuse_existing(root: Path, mp: pytest.MonkeyPatch) -> dict[str, Any]:
    freeze(mp, _CAL_T0 + 3_600_000)
    http = offline_http(mp)
    capture_dir = root / "hl_mm_calibration"
    _cal_capture(capture_dir, {"io:NBIS": 45.0, "xyz:SOXL": 28.0})
    _write_json(
        capture_dir / "calibration.json",
        {
            "xyz:OLD": {"observed_at_ms": _CAL_T0 - 3_600_000, "l2_ticks": 300, "median_book_spread_bps": 5.0, "maker_fee_bps": 0.3},
            "xyz:STALE": {"observed_at_ms": _CAL_T0 - 72 * 3_600_000, "l2_ticks": 300},
        },
    )
    _write_json(capture_dir / "tkan_models.json", {"xyz:OLD": {"weights": [0.1, 0.2]}})
    _write_json(root / "hl_mm_paper_queue" / "summary.json", {"summaries": {"io:NBIS": {"ewma_kappa": 0.42, "ewma_markout_bps": -0.8}}})
    cli = invoke(
        load_script("mm_calibration"),
        [
            "--coins",
            "io:NBIS,xyz:SOXL",
            "--reuse-existing",
            "--capture-dir",
            str(capture_dir),
            "--no-sync-paper-universe",
            "--horizon-sec",
            "5",
            "--adverse-horizon-sec",
            "10",
            "--report-path",
            str(root / "report.md"),
        ],
    )
    return {"cli": cli, "http": http}


def cal_record_with_prefilter(root: Path, mp: pytest.MonkeyPatch) -> dict[str, Any]:
    calls: list[Any] = []
    freeze(mp, _CAL_T0 + 600_000)

    def _routes(request: httpx.Request) -> Any:
        body = json.loads(request.content or b"{}")
        if request.url.host == "api.hyperliquid.xyz" and body.get("type") == "l2Book":
            wide = {"BTC": ("99990", "100010"), "ETH": ("2499.9", "2500.1"), "SOL": ("149.9", "150.1")}
            bid, ask = wide.get(str(body.get("coin")), ("1.0", "1.0001"))
            return {"coin": body.get("coin"), "time": _CAL_T0, "levels": [[{"px": bid, "sz": "5", "n": 1}], [{"px": ask, "sz": "5", "n": 1}]]}
        return None

    http = offline_http(mp, _routes)
    capture_dir = root / "hl_mm_calibration"

    async def _record(coins: list[str], *, duration_sec: float, output_dir: Path, ws_url: str) -> dict[str, Any]:
        calls.append(["record_hl_microstructure", list(coins), duration_sec, ws_url])
        return _cal_capture(Path(output_dir), {c: 100.0 + 10.0 * i for i, c in enumerate(coins)})

    mp.setattr(ms, "record_hl_microstructure", _record)
    cli = invoke(
        load_script("mm_calibration"),
        [
            "--coins",
            "BTC,ETH,SOL",
            "--capture-dir",
            str(capture_dir),
            "--no-sync-paper-universe",
            "--no-hip3-growth-mode",
            "--duration-sec",
            "30",
            "--min-bbo-bps",
            "1.4",
            "--no-reuse-bus-snapshots",
        ],
    )
    return {"cli": cli, "calls": calls, "http": http}


# --------------------------------------------------------------------------- micro-alpha paper tick

_MA_HOUR = 1_796_000_400_000  # 2026-11-30 01:00 UTC
_H, _M = 3_600_000, 60_000
_MA_MARKS = {"BTC": 90_000.0, "ETH": 3_000.0, "PENDLE": 5.0, "kPEPE": 0.01, "XMR": 150.0}
_MA_FUNDING = {"BTC": 0.0000125, "ETH": -0.00001, "PENDLE": 0.0012, "kPEPE": -0.0009, "XMR": 0.0011}
_MA_OI_USD = {"BTC": 2e9, "ETH": 9e8, "PENDLE": 3e7, "kPEPE": 7e6, "XMR": 4e5}


def _ma_wave(coin: str, t_ms: int) -> float:
    """A deterministic price path: BTC moves on a fixed hourly pattern, alts follow it plus their own ripple."""
    h, m = t_ms // _H, t_ms // _M % 60
    btc = 0.004 * ((h * 7) % 5 - 2) + 0.0001 * (m % 7 - 3)
    own = 0.0 if coin == "BTC" else 0.0006 * ((h * (3 + len(coin))) % 7 - 3)
    return _MA_MARKS.get(coin, 1.0) * (1.0 + (1.0 if coin == "BTC" else 1.2) * btc + own)


def _ma_routes(now: dict[str, int]) -> Callable[[httpx.Request], Any]:
    """Hyperliquid ``/info`` answers as of ``now["ms"]``; ``now["broken"]`` damages ``metaAndAssetCtxs``."""

    def routes(request: httpx.Request) -> Any:
        if request.url.host != "api.hyperliquid.xyz":
            return None
        body = json.loads(request.content or b"{}")
        kind, req = body.get("type"), body.get("req") or {}
        if kind == "metaAndAssetCtxs":
            if now.get("broken"):
                return {"error": "busy"}
            universe: list[Any] = [{"name": c} for c in _MA_MARKS] + [{"name": "OLD", "isDelisted": True}, {"name": ""}, "junk", {"name": "ODD"}]
            ctxs: list[Any] = [
                {
                    "markPx": str(px),
                    "funding": str(_MA_FUNDING[c]),
                    "openInterest": str(_MA_OI_USD[c] / px),
                    "impactPxs": [str(px * 0.9996), str(px * 1.0004)],
                }
                for c, px in _MA_MARKS.items()
            ]
            return [{"universe": universe}, [*ctxs, {}, {}, {}, {"markPx": "x", "funding": "y", "openInterest": "z", "impactPxs": ["a", 1]}]]
        if kind == "allMids":
            return {**{c: str(px) for c, px in _MA_MARKS.items()}, "@107": "bad"}
        if kind == "candleSnapshot":
            step = _M if req["interval"] == "1m" else _H
            first = (int(req["startTime"]) + step - 1) // step * step
            coin = str(req["coin"])
            bars: list[Any] = [
                {"t": t, "o": str(_ma_wave(coin, t)), "c": str(_ma_wave(coin, t + step - 1)), "l": str(_ma_wave(coin, t) * 0.97), "h": str(_ma_wave(coin, t) * 1.01)}
                for t in range(first, min(int(req["endTime"]), now["ms"]), step)
            ]
            return [*bars, "junk", {"t": "x"}] if step == _H else bars
        if kind == "fundingHistory":
            coin, first = str(body["coin"]), (int(body["startTime"]) - 76 + _H - 1) // _H
            hours = range(first, (min(int(body.get("endTime") or now["ms"]), now["ms"]) - 76) // _H + 1)
            return [{"coin": coin, "fundingRate": str(_MA_FUNDING.get(coin, 0.0)), "premium": "0", "time": h * _H + 76} for h in hours]
        if kind == "l2Book":
            px = _MA_MARKS.get(str(body.get("coin")), 1.0)
            levels = [[{"px": str(px * (1 + s * (1 + i) * 5e-5)), "sz": str(900.0 / px), "n": 1} for i in range(9)] for s in (-1, 1)]
            return {"coin": body.get("coin"), "time": now["ms"], "levels": levels}
        return None

    return routes


def _ma_seed(root: Path, observed_ms: int) -> Path:
    paper = root / "paper"
    wall = {"coin": "ETH", "mark_px": 3_000.0, "long_liq_0_2_usd": 6e7, "long_liq_2_5_usd": 0.0, "short_liq_0_2_usd": 1e6,
            "short_liq_2_5_usd": 0.0, "nearest_long_dist_pct": 0.5, "nearest_short_dist_pct": 4.0}  # fmt: skip
    row = {"coin": "PENDLE", "mark_px": 5.0, "open_interest_usd": 3e7, "funding_hourly_bps": 11.0, "funding_apr_pct": 963.6,
           "receiver_side": "short", "net_capture_1m_bps": 7.0, "net_capture_5m_bps": 9.0}  # fmt: skip
    _write_json(paper / "hl_liq_funding" / "latest.json", {"observed_at_ms": observed_ms, "clusters": [wall], "funding_micro": [row]})
    _write_json(paper / "hl_hyperevm_defi" / "snapshot.json", {"observed_at_ms": observed_ms, "tier0_lending_apr_pct": 9.5})
    return paper / "hl_micro_alpha_paper"


def _ma_clock(mp: pytest.MonkeyPatch, now: dict[str, int], ms: int, env: dict[str, str] | None = None) -> None:
    now["ms"] = ms
    freeze(mp, ms, env)


def ma_window_then_exit(root: Path, mp: pytest.MonkeyPatch) -> dict[str, Any]:
    """:56:30 entry against live scans, :12:00 settlement exit on ``fundingHistory``, then a duplicate run."""
    now: dict[str, int] = {}
    http = offline_http(mp, _ma_routes(now))
    state_dir = _ma_seed(root, _MA_HOUR - 10 * _M)
    _publish_snapshot(state_dir.parent, _MA_HOUR - 4 * _M)
    script = load_script("micro_alpha_paper_tick")
    runs = []
    for ms, extra in ((_MA_HOUR - 210_000, []), (_MA_HOUR + 12 * _M, ["--report-path", str(root / "out" / "ma.md")]), (_MA_HOUR + 12 * _M + 30_000, [])):
        _ma_clock(mp, now, ms)
        runs.append({"cli": invoke(script, ["--state-dir", str(state_dir), *extra]), "http": [*http]})
        http.clear()
    return {"runs": runs}


def ma_offline_exit_only(root: Path, mp: pytest.MonkeyPatch) -> dict[str, Any]:
    """Every request fails: the open trade of the book waits, nothing opens, the report is still written."""
    now: dict[str, int] = {}
    _ma_clock(mp, now, _MA_HOUR + 15 * _M)
    http = offline_http(mp)
    state_dir = _ma_seed(root, _MA_HOUR - 10 * _M)
    opened = _MA_HOUR - 210_000
    trade = {"coin": "PENDLE", "side": "short", "notional_usd": 4_000.0, "entry_mark_px": 5.0, "opened_ms": opened, "beta_hedged": True, "hedge_coin": "BTC"}
    order = {"coin": "ETH", "status": "resting_alo", "side": "long", "limit_px": 2_900.0, "tp_px": 2_913.0, "sl_px": 2_890.0, "opened_ms": opened, "hours_held": 1.0}
    _write_json(state_dir / "state.json", {"equity_usd": 25_000.0, "last_tick_ms": opened, "positions": {"ETH": order}, "settlement_positions": {"PENDLE": trade}})
    cli = invoke(load_script("micro_alpha_paper_tick"), ["--state-dir", str(state_dir), "--exit-only", "--idle-cash-lending-apr-pct", "4.2"])
    return {"cli": cli, "http": http}


def ma_flags_fallbacks_telegram(root: Path, mp: pytest.MonkeyPatch) -> dict[str, Any]:
    """Non-default flags, ``allMids`` fallback, explicit snapshot paths and both Telegram outcomes."""
    from hl_quant import paper_tracker

    now: dict[str, int] = {}
    sent: list[Any] = []

    def _send(html: str, **kw: Any) -> dict[str, Any]:
        sent.append([html, sorted(kw)])
        if len(sent) > 1:
            raise RuntimeError("telegram is down")
        return {"ok": True}

    mp.setattr(paper_tracker, "load_telegram_credentials", lambda _paths: ("token", "chat", None))
    mp.setattr(paper_tracker, "send_telegram_rich_message", _send)
    state_dir = _ma_seed(root, _MA_HOUR - 10 * _M)
    flags = [
        "--state-dir", str(state_dir), "--snapshot-path", str(state_dir.parent / "hl_liq_funding" / "latest.json"),
        "--onchain-snapshot-path", str(root / "missing.json"), "--telegram", "--no-beta-hedge", "--taker", "--oi-scaled-clip-gate",
        "--no-economic-spread-gate", "--no-adaptive-l2-clip", "--no-residual-vol-sizing", "--allow-missing-rvol", "--no-reserve-sweep",
        "--settlement-min-snr", "0", "--settlement-min-pos-apr-pct", "20", "--settlement-min-capture-5m-bps", "-80",
        "--settlement-slot-notional-usd", "900", "--settlement-max-hold-minutes", "90", "--min-tick-interval-ms", "1000",
        "--h2-max-wall-dist-pct", "2", "--settlement-short-positive-funding-only", "--no-h2-bounce-enabled",
    ]  # fmt: skip
    script = load_script("micro_alpha_paper_tick")
    http = offline_http(mp, _ma_routes(now))
    runs = []
    for ms, broken in ((_MA_HOUR - 210_000, 0), (_MA_HOUR - 150_000, 1)):
        now["broken"] = broken
        _ma_clock(mp, now, ms, {"HL_MICRO_ALPHA_ADAPTIVE_L2_CLIP": "true"})
        runs.append({"cli": invoke(script, flags), "http": [*http]})
        http.clear()
    return {"runs": runs, "telegram": sent}


def ma_cli_contract(root: Path, mp: pytest.MonkeyPatch) -> dict[str, Any]:
    """Every flag with its default and help, and the exit codes of a wrong flag and a wrong value."""
    import typer.main

    freeze(mp, _MA_HOUR)
    http = offline_http(mp)
    script = load_script("micro_alpha_paper_tick")
    params = [
        {"name": p.name, "opts": p.opts, "off": p.secondary_opts, "default": str(p.default).replace(str(REPO_ROOT), "<REPO>"), "help": getattr(p, "help", None)}
        for p in typer.main.get_command(script.app).params
    ]
    state_dir = str(root / "never" / "hl_micro_alpha_paper")
    bad = [invoke(script, ["--state-dir", state_dir, *args]) for args in (["--no-such-flag"], ["--max-slots", "many"])]
    return {"params": params, "bad": bad, "http": http}


SCENARIOS: dict[str, Scenario] = {
    "testnet_executor__stat_arb_dry_run": exec_stat_arb_dry_run,
    "testnet_executor__composite_no_core": exec_composite_no_core,
    "testnet_executor__targets_simulated": exec_targets_simulated,
    "testnet_executor__watchdog": exec_watchdog,
    "testnet_executor__live_transfer_and_legs": exec_live_transfer_and_legs,
    "testnet_executor__live_missing_keys": exec_live_missing_keys,
    "low_latency_runner__once_shadow": ll_once_shadow,
    "low_latency_runner__once_paper": ll_once_paper,
    "low_latency_runner__refusals": ll_refusals,
    "low_latency_runner__no_snapshot": ll_no_snapshot,
    "mm_paper_tick__explicit_burst": mm_explicit_burst,
    "mm_paper_tick__auto_hip3_ws": mm_auto_hip3_ws,
    "mm_paper_tick__auto_idle": mm_auto_idle,
    "mm_calibration__reuse_existing": cal_reuse_existing,
    "mm_calibration__record_with_prefilter": cal_record_with_prefilter,
    "micro_alpha_paper_tick__window_then_exit": ma_window_then_exit,
    "micro_alpha_paper_tick__offline_exit_only": ma_offline_exit_only,
    "micro_alpha_paper_tick__flags_fallbacks_telegram": ma_flags_fallbacks_telegram,
    "micro_alpha_paper_tick__cli_contract": ma_cli_contract,
}

SECRET_VALUE_RE = re.compile(r"0x[0-9a-fA-F]{40}|\b[0-9a-fA-F]{64}\b|\b\d{8,12}:[A-Za-z0-9_-]{30,}\b")
