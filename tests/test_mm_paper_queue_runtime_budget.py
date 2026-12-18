"""Regression tests for mm_paper_queue runtime budget and HIP-3 request deduplication."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from unittest.mock import patch

import httpx
import numpy as np
import pytest
from typer.testing import CliRunner

from hl_quant import hl_hip3_builder_arb as hip3
from hl_quant import hl_lob_tkan as tkan
from hl_quant import hl_mm_avellaneda_stoikov as mm
from hl_quant import scheduler as sched
from hl_quant.apps.mm_paper import tick as mm_paper_tick_app

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_mm_paper_tick_cli():
    script_path = REPO_ROOT / "scripts" / "analytics" / "run_hl_mm_paper_tick.py"
    spec = importlib.util.spec_from_file_location("run_hl_mm_paper_tick_budget_test", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_fetch_hip3_builders_and_markets_dex_names_skips_perp_dexs() -> None:
    calls: list[dict] = []

    def _handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode("utf-8"))
        calls.append(body)
        dex = body.get("dex")
        if body.get("type") == "metaAndAssetCtxs" and dex in ("xyz", "io"):
            return httpx.Response(
                200,
                json=[
                    {"universe": [{"name": f"{dex}:NVDA", "maxLeverage": 10, "growthMode": "enabled"}]},
                    [{"markPx": "150.0", "oraclePx": "150.0", "funding": "0.0001", "dayNtlVlm": "5000000", "openInterest": "1000"}],
                ],
            )
        return httpx.Response(500)

    with httpx.Client(transport=httpx.MockTransport(_handler)) as client:
        n_empty, mkts_empty = hip3.fetch_hip3_builders_and_markets(client, dex_names=())
        assert n_empty == 0
        assert mkts_empty == []
        assert calls == []

        n_builders, markets = hip3.fetch_hip3_builders_and_markets(client, dex_names=("xyz", "io", "xyz", "  "))
        assert n_builders == 2
        assert {m.full_symbol for m in markets} == {"xyz:NVDA", "io:NVDA"}
        assert all(c.get("type") == "metaAndAssetCtxs" for c in calls)
        assert [c.get("dex") for c in calls] == ["xyz", "io"]

        calls.clear()
        n_single, mkts_single = hip3.fetch_hip3_builders_and_markets(client, dex_names="xyz")
        assert n_single == 1
        assert [m.full_symbol for m in mkts_single] == ["xyz:NVDA"]
        assert [c.get("dex") for c in calls] == ["xyz"]

        # Expired deadline_mono stops immediately with zero HTTP calls
        calls.clear()
        _, mkts_expired = hip3.fetch_hip3_builders_and_markets(client, dex_names=("xyz", "io"), deadline_mono=0.0)
        assert mkts_expired == []
        assert calls == []


def test_discover_mm_target_coins_reuses_hip3_markets_and_stops_early_at_limit() -> None:
    l2_calls: list[str] = []
    other_calls: list[dict] = []

    def _handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode("utf-8"))
        if body.get("type") == "l2Book":
            l2_calls.append(str(body.get("coin")))
            return httpx.Response(
                200,
                json={
                    "levels": [
                        [{"px": "99.90", "sz": "10"}],
                        [{"px": "100.10", "sz": "10"}],
                    ]
                },
            )
        other_calls.append(body)
        return httpx.Response(500)

    pre_markets = [
        hip3.Hip3BuilderMarket(
            dex="xyz",
            dex_full_name="TradeXYZ",
            full_symbol=f"xyz:MKT{i}",
            base_symbol=f"MKT{i}",
            mark_px=100.0,
            oracle_px=100.0,
            basis_vs_oracle_bps=0.0,
            funding_rate_h=0.0,
            funding_apr_pct=0.0,
            day_vol_usd=10_000_000.0 - i * 100_000.0,
            oi_usd=1_000_000.0,
            only_isolated=False,
            max_leverage=10,
            growth_mode=True,
        )
        for i in range(16)
    ]

    with httpx.Client(transport=httpx.MockTransport(_handler)) as client:
        found = mm.discover_mm_target_coins(
            client,
            include_hip3_growth=True,
            include_mid_liq_alts=False,
            min_book_spread_bps=2.5,
            hip3_min_book_spread_bps=2.5,
            max_coins=4,
            hip3_markets=pre_markets,
        )

    assert found == ("xyz:MKT0", "xyz:MKT1", "xyz:MKT2", "xyz:MKT3")
    assert other_calls == []
    assert len(l2_calls) == 4


def test_run_hl_mm_paper_tick_deduplicates_hip3_sweeps_and_narrows_refreshes(tmp_path: Path) -> None:
    cli_mod = _load_mm_paper_tick_cli()

    # Seed a fitted T-KAN model so warm_up_tkan_micro_burst actually executes and triggers post-warmup refresh
    rng = np.random.default_rng(7)
    X = rng.normal(0.0, 1.0, size=(80, 4))
    y = 0.4 * X[:, 0] + rng.normal(0.0, 0.05, size=80)
    fc = tkan.TemporalKANSplineForecaster()
    fc.fit(X, y)
    cal_dir = tmp_path / "hl_mm_calibration"
    cal_dir.mkdir(parents=True, exist_ok=True)
    tkan.save_tkan_models_atomic(cal_dir / "tkan_models.json", {"xyz:NVDA": fc, "io:SKHX": fc})

    perp_dex_calls = 0
    meta_calls_by_dex: dict[str, int] = {}
    tick_counter = {"n": 0}
    unrelated_dexes = ("flx", "vntl", "hyna", "km")

    def _handler(req: httpx.Request) -> httpx.Response:
        nonlocal perp_dex_calls
        body = json.loads(req.content.decode("utf-8"))
        req_type = body.get("type")
        if req_type == "perpDexs":
            perp_dex_calls += 1
            return httpx.Response(
                200,
                json=[{"name": d, "fullName": d} for d in ("xyz", "io", *unrelated_dexes)],
            )
        if req_type == "metaAndAssetCtxs":
            dex = str(body.get("dex") or "")
            meta_calls_by_dex[dex] = meta_calls_by_dex.get(dex, 0) + 1
            if dex == "xyz":
                return httpx.Response(
                    200,
                    json=[
                        {
                            "universe": [
                                {"name": "xyz:NVDA", "maxLeverage": 10, "growthMode": "enabled"},
                                {"name": "xyz:SKHX", "maxLeverage": 10, "growthMode": "disabled"},
                            ]
                        },
                        [
                            {"markPx": "150.00", "oraclePx": "150.00", "funding": "0.0001", "dayNtlVlm": "8000000", "openInterest": "10000"},
                            {"markPx": "200.10", "oraclePx": "200.00", "funding": "0.00005", "dayNtlVlm": "2000000", "openInterest": "5000"},
                        ],
                    ],
                )
            if dex == "io":
                return httpx.Response(
                    200,
                    json=[
                        {
                            "universe": [
                                {"name": "io:SKHX", "maxLeverage": 10, "growthMode": "enabled"},
                                {"name": "io:NVDA", "maxLeverage": 10, "growthMode": "disabled"},
                            ]
                        },
                        [
                            {"markPx": "200.00", "oraclePx": "200.00", "funding": "0.00008", "dayNtlVlm": "6000000", "openInterest": "9000"},
                            {"markPx": "150.08", "oraclePx": "150.00", "funding": "0.00006", "dayNtlVlm": "3000000", "openInterest": "4000"},
                        ],
                    ],
                )
            return httpx.Response(
                200,
                json=[
                    {"universe": [{"name": f"{dex}:OTHER", "maxLeverage": 10, "growthMode": "disabled"}]},
                    [{"markPx": "10.0", "oraclePx": "10.0", "funding": "0.0", "dayNtlVlm": "10000", "openInterest": "100"}],
                ],
            )
        if req_type == "l2Book":
            tick_counter["n"] += 1
            coin = str(body.get("coin") or "")
            mid = 150.0 if "NVDA" in coin else 200.0
            return httpx.Response(
                200,
                json={
                    "time": 1_796_300_000_000 + tick_counter["n"] * 250,
                    "levels": [
                        [{"px": f"{mid - 0.10:.4f}", "sz": "100.0"}],
                        [{"px": f"{mid + 0.10:.4f}", "sz": "100.0"}],
                    ],
                },
            )
        return httpx.Response(404)

    transport = httpx.MockTransport(_handler)
    real_client_cls = httpx.Client

    def _patched_client(*args, **kwargs):
        kwargs["transport"] = transport
        return real_client_cls(*args, **kwargs)

    real_warmup = cli_mod.warm_up_tkan_micro_burst

    def _fast_warmup(data_root, client, **kwargs):
        kwargs["step_sleep_s"] = 0.0
        return real_warmup(data_root, client, **kwargs)

    runner = CliRunner()
    with (
        patch.object(cli_mod.httpx, "Client", side_effect=_patched_client),
        patch.object(mm_paper_tick_app, "warm_up_tkan_micro_burst", side_effect=_fast_warmup),
    ):
        res = runner.invoke(
            cli_mod.app,
            [
                "--data-root",
                str(tmp_path),
                "--coins",
                "AUTO",
                "--hip3-growth-mode",
                "--refresh-cycles",
                "4",
                "--refresh-interval-sec",
                "0.05",
            ],
        )

    assert res.exit_code == 0, res.output
    # Startup sweep runs perpDexs ONCE (shared across discovery, lead mids, and funding APRs)
    assert perp_dex_calls == 1
    # Unrelated builders are queried ONCE on startup and NEVER during post-warmup/burst refreshes
    for dex in unrelated_dexes:
        assert meta_calls_by_dex.get(dex) == 1
    # Relevant builders ("xyz", "io") are queried on startup + 1 post-warmup narrow refresh (not 6x!)
    assert meta_calls_by_dex["xyz"] == 2
    assert meta_calls_by_dex["io"] == 2

    saved = json.loads((tmp_path / "hl_mm_paper_queue" / "summary.json").read_text(encoding="utf-8"))
    assert saved["summaries"]["xyz:NVDA"]["funding_apr_pct"] == pytest.approx(87.6, abs=0.1)
    assert saved["summaries"]["io:SKHX"]["funding_apr_pct"] == pytest.approx(70.08, abs=0.1)
    assert saved["summaries"]["xyz:NVDA"]["lead_active"] is True
    assert saved["summaries"]["io:SKHX"]["lead_active"] is True


def test_resolve_relevant_hip3_dexes_and_transient_refresh_preservation(tmp_path: Path) -> None:
    cli_mod = _load_mm_paper_tick_cli()
    mkts = [
        hip3.Hip3BuilderMarket("xyz", "xyz", "xyz:NVDA", "NVDA", 150.0, 150.0, 0.0, 0.0, 0.0, 1e6, 1e5, False, 10, True),
        hip3.Hip3BuilderMarket("para", "para", "para:NVDA", "NVDA", 150.1, 150.0, 0.0, 0.0, 0.0, 1e6, 1e5, False, 10, False),
        hip3.Hip3BuilderMarket("km", "km", "km:GOLD", "GOLD", 2600.0, 2600.0, 0.0, 0.0, 0.0, 1e6, 1e5, False, 10, True),
    ]
    assert cli_mod.resolve_relevant_hip3_dexes(("xyz:NVDA",), mkts) == ("para", "xyz")
    assert cli_mod.resolve_relevant_hip3_dexes(("BTC", "ETH"), mkts) == ()
    assert cli_mod.resolve_relevant_hip3_dexes(("xyz:NVDA",), None) is None

    seen_lead_mids: list[dict[str, float] | None] = []

    def _fake_tick(_root: Path, **kwargs) -> dict:
        seen_lead_mids.append(kwargs.get("cex_mids"))
        return {"equity_usd": 10_000.0, "summaries": {"xyz:NVDA": {}}}

    runner = CliRunner()
    # Initial lead mids succeed for 2 coins; post-warmup refresh returns only 1 (partial failure) -> merge preserves both!
    with (
        patch.object(mm_paper_tick_app, "_fetch_hip3_markets_safe", return_value=mkts),
        patch.object(mm_paper_tick_app, "fetch_cex_bbo_mids", return_value={}),
        patch.object(
            mm_paper_tick_app,
            "fetch_hip3_lead_reference_mids",
            side_effect=[{"xyz:NVDA": 150.1, "km:GOLD": 2600.0}, {"xyz:NVDA": 150.5}],
        ),
        patch.object(mm_paper_tick_app, "fetch_mm_funding_apr_by_coin", return_value={"xyz:NVDA": 12.0, "km:GOLD": 5.0}),
        patch.object(mm_paper_tick_app, "warm_up_tkan_micro_burst", return_value=6),
        patch.object(cli_mod.mm, "fetch_deribit_btc_dvol", return_value=(None, None)),
        patch.object(cli_mod.mm, "run_mm_paper_queue_tick", side_effect=_fake_tick),
    ):
        res = runner.invoke(
            cli_mod.app,
            [
                "--data-root",
                str(tmp_path),
                "--coins",
                "xyz:NVDA,km:GOLD",
                "--refresh-cycles",
                "1",
            ],
        )

    assert res.exit_code == 0, res.output
    assert seen_lead_mids == [{"xyz:NVDA": 150.5, "km:GOLD": 2600.0}]

    # Stale cached entries must expire once age exceeds max_age_s when refreshes keep failing
    mids, ts = cli_mod._merge_and_prune_ref_mids(
        {"xyz:NVDA": 150.0, "km:GOLD": 2600.0},
        {"xyz:NVDA": 100.0, "km:GOLD": 100.0},
        {"xyz:NVDA": 151.0},
        now_mono=110.0,
        max_age_s=15.0,
    )
    assert mids == {"xyz:NVDA": 151.0, "km:GOLD": 2600.0}
    mids_expired, ts_expired = cli_mod._merge_and_prune_ref_mids(
        mids,
        ts,
        {"xyz:NVDA": 152.0},
        now_mono=120.0,
        max_age_s=15.0,
    )
    assert mids_expired == {"xyz:NVDA": 152.0}
    assert "km:GOLD" not in mids_expired and "km:GOLD" not in ts_expired
    # All-empty failure after TTL leaves no frozen prices
    mids_none, _ = cli_mod._merge_and_prune_ref_mids(
        mids_expired,
        ts_expired,
        {},
        now_mono=140.0,
        max_age_s=15.0,
    )
    assert mids_none == {}

    # CEX helper also honors an already-expired deadline without firing network requests
    cex_calls: list[str] = []

    def _cex_handler(req: httpx.Request) -> httpx.Response:
        cex_calls.append(str(req.url))
        return httpx.Response(200, json=[])

    with httpx.Client(transport=httpx.MockTransport(_cex_handler)) as cli:
        assert cli_mod.fetch_cex_bbo_mids(cli, coins=("BTC",), deadline_mono=0.0) == {}
    assert cex_calls == []


def test_mm_paper_queue_scheduler_timeout_budget_has_headroom() -> None:
    jobs = {j.name: j for j in sched.build_job_specs()}
    mm_job = jobs["mm_paper_queue"]
    assert mm_job.timeout_s == 180
    assert mm_job.timeout_s < 15 * 60
