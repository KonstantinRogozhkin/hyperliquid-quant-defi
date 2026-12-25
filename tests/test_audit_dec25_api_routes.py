"""Regression tests of the 2026-12-25 audit: names, limits and history of the API routes, edge headers."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import re
import time
from typing import Any

from fastapi import HTTPException
from fastapi.testclient import TestClient
import pandas as pd
import pytest
from starlette.requests import Request

from hl_quant.api import app as api_app
from hl_quant.api.app import create_app
from hl_quant.api.routers.diagnostics import cut_gates_lists
from hl_quant.diagnostics.telemetry import trades as trades_mod

HOUR_MS = 3_600_000
ROOT = Path(__file__).resolve().parents[1]


def _write_json(path: Path, doc: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc), encoding="utf-8")


def _client(root: Path) -> TestClient:
    return TestClient(create_app(data_root=root, build_sha="dec25", warmup=False))


def _trades(root: Path, folder: str, n: int, end_ms: int) -> None:
    rows = [
        {"ts_ms": end_ms - i * 60_000, "coin": f"C{i}", "action": "OPEN", "reason": "signal"} for i in range(n)
    ][::-1]
    (root / folder).mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(root / folder / "trades.parquet", index=False)


# --------------------------------------------------------------------------- prod-api-5: one set of strategy names


@pytest.mark.parametrize(
    ("name", "analytics_id"),
    [
        ("xs_funding_shock", "xs_funding_shock_paper"),
        ("cex_dex", "cex_dex_paper"),
        ("hip3", "hip3_paper"),
        ("boros", "boros_paper"),
        ("spot_perp_hlp", "spot_perp"),
        ("cross_dex_paper", "cross_dex"),
        ("testnet_alo", "testnet_alo_live"),
    ],
)
def test_short_strategy_names_work_on_every_route(tmp_path: Path, name: str, analytics_id: str) -> None:
    client = _client(tmp_path)
    assert client.get(f"/api/v1/strategies/{name}").json()["id"] == analytics_id
    assert client.get("/api/v1/updates", params={"strategy_id": name}).status_code == 200
    assert client.get("/api/v1/trades", params={"strategy": name}).status_code == 200


def test_unknown_strategy_is_an_error_not_an_empty_answer(tmp_path: Path) -> None:
    client = _client(tmp_path)
    assert client.get("/api/v1/strategies/nope").status_code == 404
    assert client.get("/api/v1/updates?strategy_id=nope").status_code == 404
    assert client.get("/api/v1/trades?strategy=nope").status_code == 404
    # A known strategy without a trade journal still answers with an empty list.
    empty = client.get("/api/v1/trades?strategy=autopilot")
    assert empty.status_code == 200 and empty.json()["trades"] == []


# --------------------------------------------------------------------------- prod-api-3, ext:P2-api-1a: /updates


def test_updates_feed_returns_as_many_trades_as_asked(tmp_path: Path) -> None:
    end_ms = int(time.time() * 1000)
    _trades(tmp_path, "hl_xs_funding_shock_paper", 300, end_ms)
    _trades(tmp_path, "hl_cex_dex_paper", 3, end_ms - 100 * 60_000)
    client = _client(tmp_path)
    one = client.get("/api/v1/updates?strategy_id=xs_funding_shock&limit=200").json()
    assert len(one["updates"]) == 200 and one["truncated"] is True
    both = client.get("/api/v1/updates?limit=120").json()["updates"]
    stamps = [e["ts_ms"] for e in both]
    # No hole in the feed: every trade of both books in the covered time is there.
    assert stamps == sorted(stamps, reverse=True) and len(both) == 120
    assert sum(e["strategy_id"] == "cex_dex_paper" for e in both) == 3
    few = client.get("/api/v1/updates?strategy_id=cex_dex&limit=50").json()
    assert len(few["updates"]) == 3 and few["truncated"] is False


def test_updates_limits_share_one_cache_entry(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from hl_quant import hl_strategy_updates

    monkeypatch.setattr(api_app.time, "time", lambda: 1_800_000_005.0)
    built: list[int] = []

    def feed(_root: Path, *, strategy_id: str | None, limit: int) -> list[dict[str, Any]]:
        built.append(limit)
        return [{"ts_ms": i} for i in range(limit)]

    monkeypatch.setattr(hl_strategy_updates, "build_strategy_updates_feed", feed)
    client = _client(tmp_path)
    for limit in range(1, 201):
        assert len(client.get(f"/api/v1/updates?limit={limit}").json()["updates"]) == limit
    assert len(built) == 1


# --------------------------------------------------------------------------- ext:P2-api-1b: /diagnostics/gates


def test_gates_limits_share_one_build_and_cut_every_list(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(api_app.time, "time", lambda: 1_800_000_005.0)
    built: list[int] = []

    def gates(_root: Path, *, limit: int, **_kwargs: Any) -> dict[str, Any]:
        built.append(limit)
        rows = [{"i": i} for i in range(limit)]
        return {
            "total_rejections": 500,
            "top_rejected": rows,
            "top_missed_opportunities": rows,
            "rejected_counterfactual_24h": {"items": rows, "evaluated_count": 77},
            "safety_gate_audit_24h": {"items": rows, "evaluated_count": 88},
        }

    monkeypatch.setattr(api_app, "build_gates_diagnostics_payload", gates)
    client = _client(tmp_path)
    for limit in (1, 7, 30, 100, 500):
        body = client.get(f"/api/v1/diagnostics/gates?limit={limit}").json()
        want = min(limit, 100)
        assert len(body["top_rejected"]) == len(body["top_missed_opportunities"]) == want
        assert len(body["rejected_counterfactual_24h"]["items"]) == len(body["safety_gate_audit_24h"]["items"]) == want
        assert (body["total_rejections"], body["safety_gate_audit_24h"]["evaluated_count"]) == (500, 88)
    assert built == [100]


def test_gates_cut_equals_a_build_with_that_limit(tmp_path: Path) -> None:
    now_ms = int(time.time() * 1000)
    gates = {
        f"k{i}": {"strategy_id": "cex_dex_paper", "symbol": f"C{i}", "venue": "okx", "reason": "cooldown",
                  "ts_ms": now_ms - i * 60_000, "evaluated_at_ms": now_ms, "shadow_net_pnl_24h_bps": 1.0 - i}
        for i in range(12)
    }
    _write_json(tmp_path / "hl_counterfactual" / "latest.json", {"safety_audit_gates": gates})
    full = api_app.build_gates_diagnostics_payload(tmp_path, window="24h", limit=100)
    small = api_app.build_gates_diagnostics_payload(tmp_path, window="24h", limit=5)
    assert len(full["safety_gate_audit_24h"]["items"]) == 12
    assert cut_gates_lists(full, 5) == small


# --------------------------------------------------------------------------- api-3: a trade id nobody minted


def test_unminted_trade_id_reads_no_book(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _trades(tmp_path, "hl_cex_dex_paper", 3, int(time.time() * 1000))
    monkeypatch.setattr(trades_mod, "_read_json", lambda path: pytest.fail(f"read {path}"))
    monkeypatch.setattr(trades_mod, "_extract_strategy_trades", lambda *_a, **_k: pytest.fail("ledger scan"))
    client = _client(tmp_path)
    for tid in ("zz8f3a", "bogus:BTC:1", "cex_dex:BTC:1"):
        assert client.get(f"/api/v1/trades/{tid}/timeline").status_code == 404


# --------------------------------------------------------------------------- prod-api-8: analytics of past releases


def test_past_epoch_analytics_builds_are_limited_per_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(api_app.time, "time", lambda: 1_800_000_005.0)
    history = [{"epoch_id": f"e{i}", "build_sha": f"e{i}", "cutoff_ms": 1_000 + i} for i in range(20)]
    _write_json(tmp_path / "deploy_epoch.json", {"epoch_id": "now", "cutoff_ms": 9_000, "history": history})
    built: list[tuple[str, str | None]] = []

    def analytics(_root: Path, **kwargs: Any) -> dict[str, Any]:
        built.append((kwargs.get("window", "itd"), kwargs.get("epoch_id")))
        return {"epoch": kwargs.get("epoch_id"), "window": kwargs.get("window", "itd")}

    monkeypatch.setattr(api_app, "build_desk_analytics_payload", analytics)
    client = _client(tmp_path)

    def ask(epoch: str, window: str) -> Any:
        return client.get(f"/api/v1/analytics?epoch_id={epoch}&window={window}")

    codes = [ask(f"e{i}", w).status_code for i in range(20) for w in ("itd", "7d", "24h", "since_deploy")]
    assert codes.count(200) == len(built) == 6 and set(codes) == {200, 429}
    # The last answer is still in the cache, and the current release is not limited.
    assert ask("e1", "7d").json() == {"epoch": "e1", "window": "7d"}
    assert client.get("/api/v1/analytics?window=7d").status_code == 200
    assert ask("now", "24h").status_code == 200


# --------------------------------------------------------------------------- prod-api-4: a book that stopped


def test_stopped_book_has_no_return_over_the_last_day(tmp_path: Path) -> None:
    now_ms = int(time.time() * 1000)

    def ledger(folder: str, end_ms: int) -> None:
        rows = [{"ts_ms": end_ms - i * 4 * HOUR_MS, "equity_usd": 100_000.0 + i} for i in range(60)][::-1]
        (tmp_path / folder).mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_parquet(tmp_path / folder / "ticks.parquet", index=False)
        _write_json(
            tmp_path / folder / "state.json",
            {"starting_capital_usd": 100_000.0, "equity_usd": 100_000.0, "last_tick_ms": end_ms},
        )

    ledger("hl_boros_paper", now_ms - 24 * 24 * HOUR_MS)
    ledger("hl_cex_dex_paper", now_ms - 2 * 24 * HOUR_MS)
    ledger("hl_hip3_paper", now_ms - HOUR_MS)
    board = {r["id"]: r["metrics_by_window"] for r in api_app.build_desk_analytics_payload(tmp_path)["leaderboard"]
             if r.get("metrics_by_window")}
    seen = {sid: [board[sid][w]["return_pct"] is not None for w in ("24h", "7d", "itd")]
            for sid in ("boros_paper", "cex_dex_paper", "hip3_paper")}
    assert seen == {
        "boros_paper": [False, False, True],
        "cex_dex_paper": [False, True, True],
        "hip3_paper": [True, True, True],
    }


def test_metamodel_positions_say_that_the_book_is_off(tmp_path: Path) -> None:
    tick = int(datetime(2026, 12, 1, 15, 0, tzinfo=timezone.utc).timestamp() * 1000)
    _write_json(
        tmp_path / "hl_metamodel" / "state.json",
        {"last_tick_hour_ms": tick, "positions": {"SOL": {"hl_weight": 0.1, "cex_weight": -0.1}}},
    )
    jobs = [{"name": "metamodel_paper", "enabled": False, "state": "ok"}]
    _write_json(tmp_path / "hl_worker_status.json", {"jobs": jobs})
    body = _client(tmp_path).get("/api/v1/metamodel/positions").json()
    assert body["count"] == 1 and body["disabled"] is True and body["observed_at_utc"] == "2026-12-01 15:00 UTC"
    jobs[0]["enabled"] = True
    _write_json(tmp_path / "hl_worker_status.json", {"jobs": jobs})
    assert _client(tmp_path).get("/api/v1/metamodel/positions").json()["disabled"] is False


# --------------------------------------------------------------------------- ext:P3-api: edge headers and origin check


def test_nginx_sends_hsts_to_https_visitors_and_hides_its_version() -> None:
    conf = (ROOT / "docker" / "nginx.conf").read_text(encoding="utf-8")
    assert re.search(r"^server_tokens off;", conf, re.M)
    # ``add_header`` in a location drops the inherited ones, so each block that sets headers repeats it.
    assert conf.count("add_header Strict-Transport-Security $hsts always;") == conf.count("add_header X-Content-Type-Options")
    # TLS ends at Traefik: the header depends on the forwarded scheme and is empty for plain http.
    hsts = re.search(r"map \$forwarded_proto \$hsts \{(.*?)\}", conf, re.S)
    assert hsts is not None and re.search(r'default "";\s+https\s+"max-age=\d+";', hsts.group(1))

    proto = re.search(r"map \$http_x_forwarded_proto \$forwarded_proto \{(.*?)\}", conf, re.S)
    assert proto is not None
    rules = re.findall(r"~\*(\S+)\s+(https?);", proto.group(1))

    def forwarded(value: str) -> str:
        return next((out for rx, out in rules if re.search(rx, value, re.I)), "$scheme")

    cases = {"https": "https", "http": "http", "https, https": "https", "https, http": "https", "http, https": "http",
             "": "$scheme", "httpsx": "$scheme"}
    assert {value: forwarded(value) for value in cases} == cases


@pytest.mark.parametrize(("site", "allowed"), [("", True), ("same-origin", True), ("none", True),
                                               ("same-site", False), ("cross-site", False)])
def test_auth_post_without_origin_must_come_from_our_own_page(site: str, allowed: bool) -> None:
    headers = [(b"host", b"hl.example.com")] + ([(b"sec-fetch-site", site.encode())] if site else [])
    request = Request({"type": "http", "method": "POST", "path": "/", "scheme": "https", "headers": headers,
                       "query_string": b"", "server": ("hl.example.com", 443)})
    if allowed:
        api_app._enforce_same_origin(request, "hl.example.com", set())
    else:
        with pytest.raises(HTTPException) as err:
            api_app._enforce_same_origin(request, "hl.example.com", set())
        assert err.value.status_code == 403
