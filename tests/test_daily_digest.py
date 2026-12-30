"""Offline regression tests for the unified 4-system daily Telegram digest."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest
import yaml

from hl_quant import scheduler as sched
from hl_quant.apps.daily_digest import format_daily_digest_html, run_daily_digest
from hl_quant.common.io import write_json_atomic

ROOT = Path(__file__).resolve().parents[1]


class _FakeCrowdCentClient:
    def __init__(self, rows: list[dict[str, Any]] | None = None, *, error: Exception | None = None) -> None:
        self._rows = rows or []
        self._error = error

    def list_submissions(self) -> list[dict[str, Any]]:
        if self._error is not None:
            raise self._error
        return self._rows


def test_daily_digest_full_four_system_happy_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    write_json_atomic(
        tmp_path / "hl_nmr_hedge" / "state.json",
        {
            "config_fingerprint": "48e7938956339ee5",
            "started_at_ms": 1798632000000,
            "last_bar_ms": 1798632000000,
            "days_tracked": 4.5,
            "forward_gate_days": 30,
            "gate_ready": False,
            "last_bar_utc": "2026-12-30T12:00:00Z",
            "nmr_eq_usd": 782.43,
            "bybit": {"equity_usd": 1500.41, "liquidated_bars": 0},
            "hyperliquid": {"equity_usd": 709.21, "liquidated_bars": 0},
            "last_decision": {
                "nmr_hedge_mode": "funding_gated_proxy",
                "nmr_proxy_active": False,
                "nmr_target_short_qty": 84.1,
                "nmr_funding_24h_apr_pct": 10.95,
                "nmr_liq_price_usd": 24.45,
                "nmr_squeeze_mult_to_liq": 3.5,
                "bear_regime": "CRISIS_SHORT",
                "bear_breadth_count": 2,
                "bear_targets_notional_usd": {"BTC": 141.72, "ETH": 0.0, "SOL": 142.06},
            },
        },
    )

    from hl_quant.apps.daily_digest import collector as digest_col

    monkeypatch.setenv("HL_ALLORA_WATCH_ADDRESSES", "BTC=allo1btcwatch000000,ETH=allo1ethwatch000000,XRP=allo1xrpwatch000000,SOL=allo1solwatch000000")
    monkeypatch.setattr(
        digest_col,
        "query_onchain_submissions",
        lambda *_a, **_kw: {
            "topics": [
                {"asset": "BTC", "worker_address": "allo1btcwatch000000", "confirmed_unique_nonces": 30, "failed_txs": 1, "truncated": False},
                {"asset": "ETH", "worker_address": "allo1ethwatch000000", "confirmed_unique_nonces": 32, "failed_txs": 0, "truncated": False},
                {"asset": "XRP", "worker_address": "allo1xrpwatch000000", "confirmed_unique_nonces": 28, "failed_txs": 1, "truncated": False},
                {"asset": "SOL", "worker_address": "allo1solwatch000000", "confirmed_unique_nonces": 30, "failed_txs": 0, "truncated": False},
            ],
        },
    )

    cc_client = _FakeCrowdCentClient(
        [
            {
                "username": "exploit",
                "status": "pending",
                "slot": 5,
                "is_experimental": True,
                "inference_data_release_date": "2026-12-30T14:00:00Z",
                "submitted_at": "2026-12-30T14:15:00Z",
                "score_details": {"spearman_10d": 0.0429, "unique_spearman_10d": 0.2646},
                "percentile_details": {"composite_percentile": 74.6, "unique_composite_percentile": 99.8},
                "prediction_file": "https://cc-storage.s3.amazonaws.com/secret?AWSAccessKeyId=LEAK&Signature=BAD",
            }
        ]
    )

    def _numerai_handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode("utf-8"))
        name = body["variables"]["modelName"]
        if name == "exploit3_a100_top30":
            return httpx.Response(
                200,
                json={
                    "data": {
                        "v3UserProfile": {
                            "username": name,
                            "isActive": True,
                            "roundModelPerformances": [
                                {
                                    "roundNumber": 1431,
                                    "corr20V2": 0.0312,
                                    "corr": 0.0312,
                                    "mmc": 0.0114,
                                    "neutralBmc": 0.0154,
                                    "tc": None,
                                    "roundResolved": False,
                                    "selectedStakeValue": "0.500000000000000000",
                                    "payout": None,
                                }
                            ],
                        }
                    }
                },
            )
        return httpx.Response(
            200,
            json={
                "data": {
                    "v3UserProfile": {
                        "username": name,
                        "isActive": True,
                        "roundModelPerformances": [
                            {
                                "roundNumber": 1431,
                                "corr20V2": None,
                                "corr": None,
                                "mmc": None,
                                "neutralBmc": None,
                                "tc": None,
                                "roundResolved": False,
                                "selectedStakeValue": "0.000000000000000000",
                                "payout": None,
                            }
                        ],
                    }
                }
            },
        )

    sent: list[str] = []
    with httpx.Client(transport=httpx.MockTransport(_numerai_handler)) as num_http:
        res = run_daily_digest(
            data_root=tmp_path,
            window_hours=24.0,
            classic_models=("exploit3_a100_top30",),
            crypto_models=("exploit3_hl_macro",),
            notify=True,
            alert_sender=sent.append,
            crowdcent_client=cc_client,  # type: ignore[arg-type]
            numerai_http_client=num_http,
        )

    assert res["sent"] is True
    assert len(sent) == 1
    html_out = sent[0]
    assert "Counter-NMR Hedge" in html_out
    assert "4.5/30" in html_out
    assert "NMRUSDT -84.1" in html_out
    assert "120 подтв. нонсов" in html_out
    assert "74.6%" in html_out
    assert "99.8%" in html_out
    assert "exploit3_a100_top30" in html_out
    assert "exploit3_hl_macro" in html_out
    assert "0.50 NMR" in html_out
    assert "AWSAccessKeyId" not in json.dumps(res["snapshot"])
    assert "AWSAccessKeyId" not in html_out
    assert (tmp_path / "hl_daily_digest" / "state.json").is_file()


def test_daily_digest_degrades_gracefully_and_escapes_html(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("CROWDCENT_API_KEY", raising=False)
    monkeypatch.delenv("HL_ALLORA_WATCH_ADDRESSES", raising=False)

    res = run_daily_digest(
        data_root=tmp_path,
        window_hours=24.0,
        classic_models=(),
        crypto_models=(),
        notify=False,
    )
    snap = res["snapshot"]
    assert snap["nmr_hedge"]["status"] == "uninitialized"
    assert snap["allora"]["status"] == "unconfigured"
    assert snap["crowdcent"]["status"] == "unconfigured"
    assert snap["numerai"]["status"] == "unconfigured"

    # Error handling for CrowdCent & Numerai + HTML escaping
    def _fail_handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(500, text="boom")

    with httpx.Client(transport=httpx.MockTransport(_fail_handler)) as num_http:
        res_err = run_daily_digest(
            data_root=tmp_path,
            classic_models=("<script>alert(1)</script>",),
            crypto_models=(),
            crowdcent_client=_FakeCrowdCentClient(error=httpx.ConnectError("down")),  # type: ignore[arg-type]
            numerai_http_client=num_http,
        )
    assert res_err["snapshot"]["crowdcent"]["status"] == "degraded"
    assert res_err["snapshot"]["numerai"]["status"] == "degraded"
    assert "<script>" not in res_err["html"]
    assert "&lt;script&gt;" in res_err["html"]

    rendered = format_daily_digest_html(
        {
            "generated_at_utc": "2026-12-30T11:17:00Z",
            "nmr_hedge": {"status": "ok", "days_tracked": 1, "forward_gate_days": 30, "nmr_proxy_active": True, "nmr_proxy_targets_short_qty": {"BTC": 0.01, "ETH": 0.0, "SOL": 2.0}, "nmr_funding_24h_apr_pct": -15.0, "bybit_eq_usd": 1400, "hl_eq_usd": 700, "bear_regime": "<b>FLAT</b>", "bear_breadth_count": 0, "bear_notional_usd": 0},
        }
    )
    assert "прокси (BTC, SOL)" in rendered
    assert "<b>FLAT</b>" not in rendered
    assert "&lt;b&gt;FLAT&lt;/b&gt;" in rendered


def test_daily_digest_scheduler_opt_in_and_dokploy_compose(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.delenv("HL_ENABLE_DAILY_DIGEST", raising=False)
    base_names = {j.name for j in sched.build_job_specs()}
    assert "daily_portfolio_digest" not in base_names
    opt_off = {j.name for j in sched._apply_optional_v2_scheduler_jobs(sched.build_job_specs())}
    assert "daily_portfolio_digest" not in opt_off

    monkeypatch.setenv("HL_ENABLE_DAILY_DIGEST", "true")
    opt_on = {j.name: j for j in sched._apply_optional_v2_scheduler_jobs(sched.build_job_specs())}
    job = opt_on["daily_portfolio_digest"]
    assert job.cron_expr == "17 11 * * *"
    assert job.readonly is True
    assert job.bootstrap_eligible is False
    argv = job.build_command(ROOT, tmp_path, True)
    assert "--notify" in argv
    argv_no_tg = job.build_command(ROOT, tmp_path, False)
    assert "--notify" not in argv_no_tg

    compose = yaml.safe_load((ROOT / "docker-compose.dokploy.yml").read_text(encoding="utf-8"))
    worker_env = compose["services"]["worker"]["environment"]
    assert worker_env["HL_ENABLE_DAILY_DIGEST"] == "${HL_ENABLE_DAILY_DIGEST:-true}"
    for key in (
        "HL_ALLORA_NETWORK",
        "HL_ALLORA_REST_URL",
        "HL_ALLORA_WATCH_ADDRESSES",
        "HL_DIGEST_ALLORA_WINDOW_HOURS",
        "HL_DIGEST_NUMERAI_CLASSIC_MODELS",
        "HL_DIGEST_NUMERAI_CRYPTO_MODELS",
    ):
        assert key in worker_env
    assert job.timeout_s == 180.0


def test_daily_digest_allora_truncated_marked_as_lower_bound(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from hl_quant.apps.daily_digest import collector as digest_col

    captured: dict[str, Any] = {}

    def _fake_query(*_args: Any, **kwargs: Any) -> dict[str, Any]:
        captured.update(kwargs)
        return {
            "topics": [
                {"asset": "BTC", "worker_address": "allo1btcwatch000000", "confirmed_unique_nonces": 35, "failed_txs": 0, "truncated": True},
                {"asset": "ETH", "worker_address": "allo1ethwatch000000", "confirmed_unique_nonces": 32, "failed_txs": 0, "truncated": False},
            ]
        }

    monkeypatch.setenv("HL_ALLORA_WATCH_ADDRESSES", "BTC=allo1btcwatch000000,ETH=allo1ethwatch000000")
    monkeypatch.setattr(digest_col, "query_onchain_submissions", _fake_query)

    sec = digest_col.collect_allora_section(tmp_path, window_hours=24.0)
    assert captured["max_pages"] >= 4
    assert sec["status"] == "partial"
    assert sec["truncated"] is True

    rendered = format_daily_digest_html({"generated_at_utc": "2026-12-30T11:17:00Z", "allora": sec})
    assert "≥67 подтв. нонсов" in rendered
    assert "BTC ≥35" in rendered
    assert "неполная выборка" in rendered


def test_daily_digest_crowdcent_picks_best_score_in_latest_release(tmp_path: Path) -> None:
    from hl_quant.apps.daily_digest import collector as digest_col

    cc_client = _FakeCrowdCentClient(
        [
            {
                "username": "exploit",
                "status": "pending",
                "slot": 1,
                "inference_data_release_date": "2026-12-29T14:00:00Z",
                "submitted_at": "2026-12-29T14:15:00Z",
                "score_details": {"spearman_10d": 0.12},
                "percentile_details": {"composite_percentile": 99.9, "unique_composite_percentile": 99.9},
            },
            {
                "username": "exploit",
                "status": "pending",
                "slot": 5,
                "inference_data_release_date": "2026-12-30T14:00:00Z",
                "submitted_at": "2026-12-30T14:10:00Z",
                "score_details": {"spearman_10d": 0.08},
                "percentile_details": {"composite_percentile": 99.0, "unique_composite_percentile": 95.0},
            },
            {
                "username": "exploit",
                "status": "pending",
                "slot": 2,
                "inference_data_release_date": "2026-12-30T14:00:00Z",
                "submitted_at": "2026-12-30T14:12:00Z",
                "score_details": {"spearman_10d": -0.05},
                "percentile_details": {"composite_percentile": 10.0, "unique_composite_percentile": 12.0},
            },
        ]
    )
    sec = digest_col.collect_crowdcent_section(tmp_path, client=cc_client)  # type: ignore[arg-type]
    assert sec["status"] == "ok"
    assert sec["best_scored"]["release_date"] == "2026-12-30"
    assert sec["best_scored"]["slot"] == 5
    assert sec["best_scored"]["composite_percentile"] == 99.0


def test_daily_digest_crowdcent_local_fallback_reads_inference_date(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("CROWDCENT_API_KEY", raising=False)
    write_json_atomic(tmp_path / "hl_crowdcent" / "slot5_meta.json", {"inference_date": "2026-12-30"})

    from hl_quant.apps.daily_digest import collector as digest_col

    sec = digest_col.collect_crowdcent_section(tmp_path)
    assert sec["status"] == "local_only"
    assert sec["latest_release_date"] == "2026-12-30"


def test_daily_digest_numerai_budget_enforced(tmp_path: Path) -> None:
    import time
    from hl_quant.apps.daily_digest import collector as digest_col

    calls = 0

    def _slow_handler(req: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        time.sleep(0.08)
        body = json.loads(req.content.decode("utf-8"))
        name = body["variables"]["modelName"]
        return httpx.Response(
            200,
            json={
                "data": {
                    "v3UserProfile": {
                        "username": name,
                        "isActive": True,
                        "roundModelPerformances": [
                            {"roundNumber": 1431, "selectedStakeValue": "0.10", "roundResolved": False}
                        ],
                    }
                }
            },
        )

    models = tuple(f"m{i}" for i in range(10))
    with httpx.Client(transport=httpx.MockTransport(_slow_handler)) as num_http:
        sec = digest_col.collect_numerai_section(models, (), http_client=num_http, budget_s=0.05)

    assert calls == 1
    assert sec["status"] == "partial"
    statuses = [r["status"] for r in sec["classic"]]
    assert statuses[0] == "ok"
    assert all(s == "timeout" for s in statuses[1:])
    assert all(r["error"] == "collection_budget_exceeded" for r in sec["classic"][1:])
