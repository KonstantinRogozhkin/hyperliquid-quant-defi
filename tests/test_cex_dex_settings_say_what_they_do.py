"""Settings of the CEX x DEX sleeves whose stated value has to be the one that works."""

from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from hl_quant import hl_cex_dex_paper as cdp
from hl_quant import scheduler as sched
from hl_quant.apps.cex_dex_basis import CexDexBasisConfig, run_cex_dex_basis_paper_tick
from hl_quant.diagnostics.standards import compute_config_hash
from scripts.analytics import run_hl_cex_dex_paper_tick as cli

ROOT = Path(__file__).resolve().parents[1]
T0 = 1_797_436_440_000  # 2026-12-16 15:54 UTC


def _scheduled_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[list[str], cdp.CexDexPaperConfig]:
    seen: list[cdp.CexDexPaperConfig] = []

    def tick(_client: Any, **kw: Any) -> dict[str, Any]:
        seen.append(kw["cfg"])
        return {"status": "ok", "state": {}}

    monkeypatch.setattr(cli.cdp, "run_cex_dex_paper_tick", tick)
    job = next(j for j in sched.build_job_specs() if j.name == "cex_dex_paper")
    cmd = job.build_command(ROOT, tmp_path, False)
    res = CliRunner().invoke(cli.app, cmd[2:])
    assert res.exit_code == 0, res.output
    return cmd, seen[0]


def test_scheduler_passes_no_kraken_hurdle_that_does_not_apply(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """It used to pass 14%, while the common 22% decided: the hurdle and the live config epoch stay as they were."""
    monkeypatch.delenv("HL_CEX_DEX_KRAKEN_ENTRY_APR_PCT", raising=False)
    cmd, cfg = _scheduled_config(tmp_path, monkeypatch)
    assert "--kraken-entry-apr-pct" not in cmd
    assert cfg.entry_apr_pct_for("kraken_futures") == cfg.entry_apr_pct == 22.0
    assert compute_config_hash({**cfg.to_dict(), "kraken_futures_entry_apr_pct": 14.0}) == compute_config_hash(cfg)

    monkeypatch.setenv("HL_CEX_DEX_KRAKEN_ENTRY_APR_PCT", "28")
    _, raised = _scheduled_config(tmp_path, monkeypatch)
    assert raised.entry_apr_pct_for("kraken_futures") == 28.0 and raised.entry_apr_pct_for("okx") == 22.0


def test_every_basis_slot_can_be_filled(tmp_path: Path) -> None:
    """Five slots were declared, but four pairs of $16k use up the 85% of the sleeve's capital."""
    cfg = CexDexBasisConfig(min_persist_ticks=1, use_fx_normalized_basis=False)
    state = {"starting_capital_usd": 50_000.0, "equity_usd": 50_758.0, "last_tick_ms": T0 - 3_600_000, "positions": []}
    (tmp_path / "state.json").write_text(json.dumps(state), encoding="utf-8")
    side = {"day_vol_usd": 500e6, "oi_usd": 300e6}
    coins = [f"C{i}" for i in range(8)]
    # Each venue is slightly cheaper than the others on its own coins, so the best pairs spread over the venues.
    quotes = {
        venue: {c: {**side, "funding_apr_pct": 0.0, "mark_px": 99.9 if i % 4 == n else 100.0} for i, c in enumerate(coins)}
        for n, venue in enumerate(("okx", "bybit", "gate", "binance"))
    }
    res = run_cex_dex_basis_paper_tick(
        None, state_dir=tmp_path, cfg=cfg, now_ms=T0,
        hl_quotes={c: {**side, "funding_apr_pct": 60.0, "mark_px": 100.5} for c in coins}, cex_quotes=quotes,
    )  # fmt: skip
    pairs = res["state"]["positions"]
    assert len(pairs) == cfg.max_slots
    assert max(Counter(p["cex_venue"] for p in pairs).values()) <= 2
