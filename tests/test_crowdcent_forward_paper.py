"""Regression tests for the isolated 0%-capital CrowdCent ``crowdcent_v1`` forward-paper tracks."""

from __future__ import annotations

import ast
from datetime import date, datetime, timezone
import json
from pathlib import Path

import pandas as pd
import pytest

from hl_quant.alpha.forward_paper.crowdcent_catalog import (
    CROWDCENT_FEED_DIR_NAME,
    CROWDCENT_FP_GROUP,
    load_crowdcent_fp_catalog,
)
from hl_quant.alpha.forward_paper.crowdcent_signals import compute_crowdcent_fp_target_weights
from hl_quant.alpha.forward_paper.tracker import build_forward_paper_view, run_forward_paper_tick
from hl_quant.alpha.forward_paper.venues import MarketSnapshot
from hl_quant.apps.crowdcent.v3_pipeline import mirror_crowdcent_forward_paper_feed


def _make_snapshot(n_coins: int = 60) -> MarketSnapshot:
    coins = [f"COIN{i:02d}" for i in range(n_coins)]
    marks = {c: 10.0 + i for i, c in enumerate(coins)}
    funding = {c: 0.0 for c in coins}
    return MarketSnapshot(
        marks=marks,
        funding_hourly=funding,
        perp_daily=pd.DataFrame(columns=["day", "coin", "close"]),
        venue_daily=pd.DataFrame(columns=["day", "coin", "venue", "close"]),
        hl_all_marks=marks,
        hl_all_funding_hourly=funding,
        venue_health={},
    )


def _write_submission(feed_dir: Path, n_coins: int = 60, filename: str = "submission_slot5.parquet") -> None:
    feed_dir.mkdir(parents=True, exist_ok=True)
    rows = [
        {"id": f"COIN{i:02d}", "pred_10d": float(i) / max(1, n_coins - 1), "pred_30d": 0.5}
        for i in range(n_coins)
    ]
    pd.DataFrame(rows).to_parquet(feed_dir / filename, index=False)


def _write_meta_model(feed_dir: Path, dates: list[date], n_coins: int = 60, filename: str = "meta_model.parquet") -> None:
    feed_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for d in dates:
        for i in range(n_coins):
            score = float(i) / max(1, n_coins - 1) if d.day % 2 == 0 else float(n_coins - 1 - i) / max(1, n_coins - 1)
            rows.append({"id": f"COIN{i:02d}", "pred_10d": score, "pred_30d": 0.5, "release_date": d})
    pd.DataFrame(rows).to_parquet(feed_dir / filename, index=False)


def test_crowdcent_forward_paper_modules_have_no_ml_imports() -> None:
    forbidden = ("torch", "lightgbm", "xgboost", "catboost", "sklearn", "hl_quant.apps.crowdcent")
    base = Path("src/hl_quant/alpha/forward_paper")
    for name in ("crowdcent_catalog.py", "crowdcent_signals.py"):
        tree = ast.parse((base / name).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith(forbidden), f"{name} imports {alias.name}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith(forbidden), f"{name} imports from {node.module}"


def test_crowdcent_catalog_specs() -> None:
    specs = load_crowdcent_fp_catalog()
    assert len(specs) == 2
    by_id = {s.candidate_id: s for s in specs}
    assert set(by_id) == {"CC1_HL_V5_UNIQUE_10D", "CC1_METAMODEL_10D"}
    for spec in specs:
        assert spec.group == CROWDCENT_FP_GROUP
        assert spec.rebalance_hours == 240
        assert spec.signal_version == 1
    assert by_id["CC1_METAMODEL_10D"].research_sharpe == pytest.approx(1.27)
    assert by_id["CC1_METAMODEL_10D"].research_max_dd_pct == pytest.approx(7.2)


def test_slot5_submission_hermetic_fresh_stale_and_future(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("HL_CROWDCENT_CACHE_DIR", raising=False)
    by_id = {s.candidate_id: s for s in load_crowdcent_fp_catalog()}
    spec = by_id["CC1_HL_V5_UNIQUE_10D"]
    snap = _make_snapshot(60)
    as_of = pd.Timestamp("2026-12-28T18:00:00Z")

    # Missing feed directory -> None (must never leak developer .neira/ cache)
    assert compute_crowdcent_fp_target_weights(spec, snap, pd.DataFrame(), {}, as_of_utc=as_of, data_root=tmp_path) is None

    feed_dir = tmp_path / CROWDCENT_FEED_DIR_NAME
    _write_submission(feed_dir, n_coins=60)
    (feed_dir / "slot5_meta.json").write_text(
        json.dumps({"inference_date": "2026-12-28", "submitted_at_utc": "2026-12-28T15:00:00Z"}),
        encoding="utf-8",
    )
    weights = compute_crowdcent_fp_target_weights(spec, snap, pd.DataFrame(), {}, as_of_utc=as_of, data_root=tmp_path)
    assert weights is not None
    assert len(weights) == 30
    assert sum(weights.values()) == pytest.approx(0.0, abs=1e-12)
    assert sum(abs(v) for v in weights.values()) == pytest.approx(1.0, abs=1e-12)
    assert max(abs(v) for v in weights.values()) <= 0.05 + 1e-12
    assert weights["COIN59"] > 0.0 and weights["COIN00"] < 0.0

    # Stale (> 5 days) -> None
    (feed_dir / "slot5_meta.json").write_text(json.dumps({"inference_date": "2026-12-20"}), encoding="utf-8")
    assert compute_crowdcent_fp_target_weights(spec, snap, pd.DataFrame(), {}, as_of_utc=as_of, data_root=tmp_path) is None

    # Future timestamp (> as_of_utc) -> None
    (feed_dir / "slot5_meta.json").write_text(json.dumps({"submitted_at_utc": "2026-12-29T00:00:00Z"}), encoding="utf-8")
    assert compute_crowdcent_fp_target_weights(spec, snap, pd.DataFrame(), {}, as_of_utc=as_of, data_root=tmp_path) is None

    # Fresh submission time MUST NOT mask stale inference_date (> 5 days)
    (feed_dir / "slot5_meta.json").write_text(
        json.dumps({"inference_date": "2026-12-20", "submitted_at_utc": "2026-12-28T15:00:00Z"}),
        encoding="utf-8",
    )
    assert compute_crowdcent_fp_target_weights(spec, snap, pd.DataFrame(), {}, as_of_utc=as_of, data_root=tmp_path) is None


def test_slot5_symmetric_capping_when_universe_smaller_than_2k(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("HL_CROWDCENT_CACHE_DIR", raising=False)
    spec = {s.candidate_id: s for s in load_crowdcent_fp_catalog()}["CC1_HL_V5_UNIQUE_10D"]
    feed_dir = tmp_path / CROWDCENT_FEED_DIR_NAME
    _write_submission(feed_dir, n_coins=12)
    (feed_dir / "slot5_meta.json").write_text(json.dumps({"inference_date": "2026-12-28"}), encoding="utf-8")

    snap = _make_snapshot(12)
    weights = compute_crowdcent_fp_target_weights(
        spec, snap, pd.DataFrame(), {}, as_of_utc=pd.Timestamp("2026-12-28T18:00:00Z"), data_root=tmp_path
    )
    assert weights is not None
    assert len(weights) == 12
    assert sum(weights.values()) == pytest.approx(0.0, abs=1e-12)
    assert max(abs(v) for v in weights.values()) == pytest.approx(0.05, abs=1e-12)
    assert sum(abs(v) for v in weights.values()) == pytest.approx(0.60, abs=1e-12)


def test_metamodel_skips_citizen_lag_and_is_strictly_causal(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("HL_CROWDCENT_CACHE_DIR", raising=False)
    spec = {s.candidate_id: s for s in load_crowdcent_fp_catalog()}["CC1_METAMODEL_10D"]
    snap = _make_snapshot(60)
    as_of = pd.Timestamp("2026-12-28T18:00:00Z")
    feed_dir = tmp_path / CROWDCENT_FEED_DIR_NAME

    # 3-month-lagged CITIZEN file -> cleanly returns None
    _write_meta_model(feed_dir, [date(2026, 9, 25)], n_coins=60)
    assert compute_crowdcent_fp_target_weights(spec, snap, pd.DataFrame(), {}, as_of_utc=as_of, data_root=tmp_path) is None

    # Fresh live row strictly prior to as_of_day (2026-12-27 < 2026-12-28) -> active K=20 L/S
    _write_meta_model(feed_dir, [date(2026, 12, 26)], n_coins=60, filename="meta_model_live.parquet")
    w_base = compute_crowdcent_fp_target_weights(spec, snap, pd.DataFrame(), {}, as_of_utc=as_of, data_root=tmp_path)
    assert w_base is not None
    assert len(w_base) == 40
    assert sum(w_base.values()) == pytest.approx(0.0, abs=1e-12)
    assert sum(abs(v) for v in w_base.values()) == pytest.approx(1.0, abs=1e-12)
    assert max(abs(v) for v in w_base.values()) <= 0.04 + 1e-12

    # Perturbing same-day / future rows must NOT change target weights (strictly causal)
    _write_meta_model(
        feed_dir,
        [date(2026, 12, 26), date(2026, 12, 28), date(2026, 12, 29)],
        n_coins=60,
        filename="meta_model_live.parquet",
    )
    w_perturbed = compute_crowdcent_fp_target_weights(spec, snap, pd.DataFrame(), {}, as_of_utc=as_of, data_root=tmp_path)
    assert w_perturbed == w_base


def test_mirror_crowdcent_feed_strips_presigned_urls(tmp_path: Path) -> None:
    cache_dir = tmp_path / "cache"
    data_root = tmp_path / "data"
    _write_submission(cache_dir, n_coins=40)
    (cache_dir / "last_submission_slot5.json").write_text(
        json.dumps(
            {
                "slot": 5,
                "preset": "v5_champion",
                "neutralization": 0.25,
                "cross_horizon": 0.15,
                "hl_weight": 0.25,
                "n_hl_features": 18,
                "receipt": {
                    "inference_data_release_date": "2026-12-28T14:02:04Z",
                    "submitted_at": "2026-12-28T16:17:07Z",
                    "prediction_file": "https://example.s3.amazonaws.com/x?AWSAccessKeyId=SECRET&Signature=SIG",
                },
            }
        ),
        encoding="utf-8",
    )
    copied = mirror_crowdcent_forward_paper_feed(cache_dir, data_root=data_root)
    assert "submission_slot5.parquet" in copied
    assert "slot5_meta.json" in copied
    meta_text = (data_root / CROWDCENT_FEED_DIR_NAME / "slot5_meta.json").read_text(encoding="utf-8")
    assert "AWSAccessKeyId" not in meta_text
    assert "Signature" not in meta_text
    assert "prediction_file" not in meta_text
    parsed = json.loads(meta_text)
    assert parsed["inference_date"] == "2026-12-28"
    assert parsed["submitted_at_utc"] == "2026-12-28T16:17:07Z"
    assert parsed["slot"] == 5


def test_preserves_canonical_mixed_case_hl_symbols(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("HL_CROWDCENT_CACHE_DIR", raising=False)
    spec = {s.candidate_id: s for s in load_crowdcent_fp_catalog()}["CC1_HL_V5_UNIQUE_10D"]
    coins = ["kPEPE", "kBONK", "kSHIB"] + [f"COIN{i:02d}" for i in range(9)]
    marks = {c: 1.0 + idx for idx, c in enumerate(coins)}
    snap = MarketSnapshot(
        marks=marks,
        funding_hourly={c: 0.0 for c in coins},
        perp_daily=pd.DataFrame(columns=["day", "coin", "close"]),
        venue_daily=pd.DataFrame(columns=["day", "coin", "venue", "close"]),
        hl_all_marks=marks,
        hl_all_funding_hourly={c: 0.0 for c in coins},
        venue_health={},
    )
    feed_dir = tmp_path / CROWDCENT_FEED_DIR_NAME
    feed_dir.mkdir(parents=True, exist_ok=True)
    # Predictions use upper-cased IDs while snapshot preserves HL mixed-case symbols.
    rows = [{"id": c.upper(), "pred_10d": float(i), "pred_30d": 0.5} for i, c in enumerate(coins)]
    pd.DataFrame(rows).to_parquet(feed_dir / "submission_slot5.parquet", index=False)
    (feed_dir / "slot5_meta.json").write_text(json.dumps({"slot": 5, "inference_date": "2026-12-28"}), encoding="utf-8")

    weights = compute_crowdcent_fp_target_weights(
        spec, snap, pd.DataFrame(), {}, as_of_utc=pd.Timestamp("2026-12-28T18:00:00Z"), data_root=tmp_path
    )
    assert weights is not None
    assert "kPEPE" in weights and "KPEPE" not in weights
    assert "kBONK" in weights and "KBONK" not in weights
    assert "kSHIB" in weights and "KSHIB" not in weights
    assert sum(weights.values()) == pytest.approx(0.0, abs=1e-12)


def test_slot5_ignores_primary_slot1_latest_and_mismatched_meta(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("HL_CROWDCENT_CACHE_DIR", raising=False)
    spec = {s.candidate_id: s for s in load_crowdcent_fp_catalog()}["CC1_HL_V5_UNIQUE_10D"]
    snap = _make_snapshot(60)
    as_of = pd.Timestamp("2026-12-28T18:00:00Z")
    feed_dir = tmp_path / CROWDCENT_FEED_DIR_NAME

    # Only primary Slot 1 submission_latest.parquet + last_submission.json exist -> must stay None.
    _write_submission(feed_dir, n_coins=60, filename="submission_latest.parquet")
    (feed_dir / "last_submission.json").write_text(
        json.dumps({"slot": 1, "inference_date": "2026-12-28"}), encoding="utf-8"
    )
    assert compute_crowdcent_fp_target_weights(spec, snap, pd.DataFrame(), {}, as_of_utc=as_of, data_root=tmp_path) is None

    # Mirror must not substitute Slot 1 metadata or parquet for Slot 5.
    cache_dir = tmp_path / "cache"
    data_root = tmp_path / "data"
    _write_submission(cache_dir, n_coins=40, filename="submission_latest.parquet")
    (cache_dir / "last_submission.json").write_text(
        json.dumps({"slot": 1, "receipt": {"inference_data_release_date": "2026-12-28T14:00:00Z"}}),
        encoding="utf-8",
    )
    copied = mirror_crowdcent_forward_paper_feed(cache_dir, data_root=data_root)
    assert "submission_latest.parquet" not in copied
    assert "slot5_meta.json" not in copied


def test_mirror_predict_only_slot5_uses_fresh_generation_metadata(tmp_path: Path) -> None:
    cache_dir = tmp_path / "cache"
    data_root = tmp_path / "data"
    _write_submission(cache_dir, n_coins=40)
    # Old submission receipt (> 5 days ago) must NOT make a fresh predict-only artifact look stale.
    (cache_dir / "last_submission_slot5.json").write_text(
        json.dumps(
            {
                "slot": 5,
                "receipt": {
                    "inference_data_release_date": "2026-12-10T14:00:00Z",
                    "submitted_at": "2026-12-10T15:00:00Z",
                },
            }
        ),
        encoding="utf-8",
    )
    mirror_crowdcent_forward_paper_feed(
        cache_dir,
        data_root=data_root,
        slot_entries=[{"slot": 5, "preset": "v5_champion", "neutralization": 0.25, "hl_weight": 0.25}],
        inference_date="2026-12-28",
    )
    parsed = json.loads((data_root / CROWDCENT_FEED_DIR_NAME / "slot5_meta.json").read_text(encoding="utf-8"))
    assert parsed["slot"] == 5
    assert parsed["inference_date"] == "2026-12-28"
    assert parsed["submitted_at_utc"] is None
    assert parsed["generated_at_utc"] is not None


def test_mirror_default_root_resolves_to_paper_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cache_dir = tmp_path / "cache"
    _write_submission(cache_dir, n_coins=20)
    monkeypatch.delenv("HL_DATA_ROOT", raising=False)
    monkeypatch.setenv("HL_DATA_DIR", str(tmp_path / "hl_data"))
    copied = mirror_crowdcent_forward_paper_feed(cache_dir)
    assert Path(copied["submission_slot5.parquet"]) == tmp_path / "hl_data" / "paper" / CROWDCENT_FEED_DIR_NAME / "submission_slot5.parquet"


def test_tracker_and_view_integrate_crowdcent_v1_isolated(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("HL_CROWDCENT_CACHE_DIR", raising=False)
    feed_dir = tmp_path / CROWDCENT_FEED_DIR_NAME
    _write_submission(feed_dir, n_coins=60)
    (feed_dir / "slot5_meta.json").write_text(
        json.dumps({"inference_date": "2026-12-28", "submitted_at_utc": "2026-12-28T15:00:00Z"}),
        encoding="utf-8",
    )
    _write_meta_model(feed_dir, [date(2026, 9, 25)], n_coins=60)

    now = datetime(2026, 12, 28, 18, 0, tzinfo=timezone.utc)
    snap = _make_snapshot(60)
    run_forward_paper_tick(tmp_path, now_utc=now, fetcher=lambda _cache, _now: snap)
    view = build_forward_paper_view(tmp_path)
    assert len(view["candidates"]) == 131
    by_id = {c["candidate_id"]: c for c in view["candidates"]}
    slot5 = by_id["CC1_HL_V5_UNIQUE_10D"]
    meta = by_id["CC1_METAMODEL_10D"]
    assert slot5["isolated_from_capital"] is True
    assert slot5["capital_weight_pct"] == 0.0
    assert slot5["active_positions"] == 30
    assert meta["isolated_from_capital"] is True
    assert meta["capital_weight_pct"] == 0.0
    assert meta["status"] == "pending"
    assert meta["active_positions"] == 0
