"""``/api/v1/overview``: paper books come from the registry, ``view=desk`` only leaves unread branches out."""

from __future__ import annotations

import copy
import json
from pathlib import Path
import re
from typing import Any

from fastapi.testclient import TestClient
import pytest

from hl_quant.api import overview_payload
from hl_quant.api.app import create_app
from hl_quant.api.overview_views import DESK_OMITTED_BOOK_KEYS, DESK_OMITTED_PATHS, desk_view
from hl_quant.api.routers import overview as overview_router

FRONTEND_SRC = Path(__file__).resolve().parents[1] / "frontend" / "src"
# Type declarations and the prose of the release chronicle: neither reads a payload.
_NOT_READERS = {"types.ts", "types.generated.ts", "changelogData.ts"}
_BOT_TOKEN = "bot123456:" + "A" * 30

_SLEEVES = (
    "spot_perp_paper",
    "cross_dex_paper",
    "cex_dex_paper",
    "hip3_paper",
    "stat_arb_paper",
    "boros_paper",
    "micro_alpha_paper",
    "xsec_alpha_paper",
    "xs_funding_shock_paper",
    "xs_session_vol_paper",
    "xs_clv_pressure_paper",
    "xs_funding_vr_paper",
    "listing_short_paper",
    "promoted_alpha_pool_paper",
)
_SANDBOX = (
    "options_vrp_paper",
    "hip3_tradfi_mm_paper",
    "hip3_equity_rv_paper",
    "cex_dex_basis_paper",
    "crowding_fade_paper",
    "hlp_flow_liq_paper",
)


def _write(path: Path, doc: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc), encoding="utf-8")


def _seed(root: Path) -> None:
    for state_file in overview_payload.PAPER_BOOK_FILES.values():
        _write(
            root / state_file,
            {
                "equity_usd": 10_000.0,
                "positions": {"BTC": {"notional_usd": 5.0}},
                "entry_halt": {"reason": "h6_feed_stale"},
                "last_error": f"boom {_BOT_TOKEN}",
                **{key: [1, 2, 3] for key in DESK_OMITTED_BOOK_KEYS},
            },
        )
    _write(
        root / "hl_mm_paper_queue" / "summary.json",
        {"equity_usd": 9_970.0, "summaries": {"BTC": {"coin": "BTC", "net_pnl_usd": 1.0}}},
    )
    _write(root / "hl_frontier_history" / "latest_summary.json", {"hlp_apr_pct": 4.0, "tick_timestamps_ms": [1, 2]})


@pytest.fixture
def client(tmp_path: Path) -> TestClient:
    _seed(tmp_path)
    return TestClient(create_app(data_root=tmp_path, build_sha="desk", warmup=False))


# --------------------------------------------------------------------------- books from the registry


def test_books_and_their_key_order_are_the_former_ones(client: TestClient) -> None:
    assert tuple(overview_payload.PAPER_BOOK_FILES.items()) == tuple(
        (book, f"hl_{book}/state.json") for book in (*_SLEEVES, *_SANDBOX)
    )
    assert overview_router._SUMMARY_KEYS == (
        "generated_at_utc",
        "autopilot",
        "hlp_metrics",
        *_SLEEVES,
        "promoted_alpha_pool_summary",
        "forward_paper_summary",
        "uw_feed_summary",
        *_SANDBOX,
        "paper",
    )
    body = client.get("/api/v1/overview").json()
    after_queue = list(body)[list(body).index("mm_paper_queue") + 1 :]
    read_here = [book for book in (*_SLEEVES, *_SANDBOX) if book in after_queue]
    # The dashboard document brings the carry and stat-arb books; the rest follow the MM queue without a gap.
    assert read_here == [*_SLEEVES[5:], *_SANDBOX]
    assert after_queue[: len(read_here)] == read_here
    assert all(body[book]["equity_usd"] == 10_000.0 for book in (*_SLEEVES, *_SANDBOX))


def test_a_new_book_needs_no_change_in_the_overview(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(overview_payload.PAPER_BOOK_FILES, "new_book_paper", "hl_new_book_paper/state.json")
    _write(
        tmp_path / "hl_new_book_paper" / "state.json",
        {"equity_usd": 1.0, "spread_history_by_key": {"BTC": [1]}, "recent_gate_passes": [1]},
    )
    client = TestClient(create_app(data_root=tmp_path, build_sha="new", warmup=False))
    assert client.get("/api/v1/overview").json()["new_book_paper"] == {"equity_usd": 1.0, "recent_gate_passes": [1]}
    assert client.get("/api/v1/overview?view=desk").json()["new_book_paper"] == {"equity_usd": 1.0}


# --------------------------------------------------------------------------- view=desk


def _delete(doc: dict[str, Any], path: str) -> None:
    *parents, leaf = path.split(".")
    node: Any = doc
    for name in parents:
        node = node.get(name) if isinstance(node, dict) else None
    if isinstance(node, dict):
        node.pop(leaf, None)


def _expected_desk(full: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(full)
    for path in DESK_OMITTED_PATHS:
        _delete(out, path)
    for book in overview_payload.PAPER_BOOK_FILES:
        for key in DESK_OMITTED_BOOK_KEYS:
            _delete(out, f"{book}.{key}")
    return out


def test_desk_view_removes_paths_and_changes_nothing_else() -> None:
    doc: dict[str, Any] = {"generated_at_utc": "now", "hip3": None, "hyperevm": [1], "autopilot": {"net": 1}}
    for path in DESK_OMITTED_PATHS:
        *parents, leaf = path.split(".")
        node = doc
        for name in parents:
            if not isinstance(node.get(name), dict):
                node[name] = {"kept": name}
            node = node[name]
        node[leaf] = {"heavy": [path]}
    doc["boros_paper"] = {"positions": {}, **dict.fromkeys(DESK_OMITTED_BOOK_KEYS, 1)}
    doc["stat_arb_paper"] = None
    before = copy.deepcopy(doc)
    got = desk_view(doc, overview_payload.PAPER_BOOK_FILES)
    assert doc == before
    assert got == _expected_desk(before)
    assert got["mm_paper_queue"] == {"kept": "mm_paper_queue"} and got["boros_paper"] == {"positions": {}}
    assert "mm_session" not in got and got["autopilot"]["cta_state"] == {"kept": "cta_state"}
    # Missing, null and non-dict parents are left as they are.
    odd = {"hip3": None, "hyperevm": [1], "autopilot": {"net": 1}}
    assert desk_view(odd, overview_payload.PAPER_BOOK_FILES) == odd


def test_the_document_without_view_stays_complete(client: TestClient) -> None:
    body = client.get("/api/v1/overview").json()
    assert {path for path in DESK_OMITTED_PATHS if "." not in path} <= set(body)
    assert body["mm_session"]["summaries"] == body["mm_paper_queue"]["summaries"] == {
        "BTC": {"coin": "BTC", "net_pnl_usd": 1.0}
    }
    assert body["frontier_history"]["tick_timestamps_ms"] == [1, 2]
    assert set(body["boros_paper"]) >= DESK_OMITTED_BOOK_KEYS
    assert client.get("/api/v1/overview?include=all").json() == body


def test_desk_response_equals_the_full_one_without_the_paths(client: TestClient) -> None:
    full = client.get("/api/v1/overview")
    desk = client.get("/api/v1/overview?view=desk")
    assert desk.status_code == 200 and desk.headers["cache-control"] == "no-store"
    expected = _expected_desk(full.json())
    assert desk.json() == expected and list(desk.json()) == list(expected)
    assert expected["mm_paper_queue"]["equity_usd"] == 9_970.0
    assert expected["boros_paper"]["entry_halt"] == {"reason": "h6_feed_stale"}
    assert _BOT_TOKEN not in desk.text and "[REDACTED]" in desk.text
    # Its own validator: a page never gets a 304 for the other shape.
    etag = desk.headers["etag"]
    assert etag != full.headers["etag"]
    assert client.get("/api/v1/overview?view=desk", headers={"If-None-Match": etag}).status_code == 304
    assert client.get("/api/v1/overview", headers={"If-None-Match": etag}).status_code == 200
    assert client.get("/api/v1/overview?view=desk").content == desk.content


def test_view_combines_with_include(client: TestClient) -> None:
    url = "/api/v1/overview?include=boros_paper,frontier_history,mm_session"
    whole, desk = client.get(url), client.get(f"{url}&view=desk")
    assert whole.headers["etag"] != desk.headers["etag"]
    assert whole.json()["frontier_history"]["tick_timestamps_ms"] == [1, 2] and "mm_session" in whole.json()
    assert desk.json() == _expected_desk(whole.json())
    assert client.get("/api/v1/overview?include=all&view=desk").content == client.get(
        "/api/v1/overview?view=desk"
    ).content
    assert client.get("/api/v1/overview?view=nope").status_code == 422


def test_no_frontend_file_reads_an_omitted_name() -> None:
    names = {path.rsplit(".", 1)[-1] for path in DESK_OMITTED_PATHS} | DESK_OMITTED_BOOK_KEYS
    word = re.compile(rf"\b(?:{'|'.join(sorted(names))})\b")
    files = [
        path
        for path in sorted(FRONTEND_SRC.rglob("*.ts*"))
        if "__tests__" not in path.parts and path.name not in _NOT_READERS and path.parent != FRONTEND_SRC / "types"
    ]
    assert len(files) > 50
    readers = {
        path.relative_to(FRONTEND_SRC).as_posix(): sorted(set(hits))
        for path in files
        if (hits := word.findall(path.read_text(encoding="utf-8")))
    }
    assert not readers, f"take these names out of overview_views.py, the desk reads them now: {readers}"
